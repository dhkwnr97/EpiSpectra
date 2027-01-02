"""Which variants get a mechanism card."""

from collections.abc import Mapping, Sequence
from typing import Any

import polars as pl
import pytest
from pydantic import ValidationError

from epispectra.config import CardsConfig
from epispectra.m6.cards import select_card_variants


def posterior_frame(loci: Mapping[str, Sequence[tuple[float, bool]]]) -> pl.DataFrame:
    """The columns of ``m5_posterior`` that are read, from ``(pip, in_cs95)`` in rank order."""
    rows = [
        (locus_id, f"{locus_id}:v{rank:02d}", pip, in_cs, rank)
        for locus_id, variants in loci.items()
        for rank, (pip, in_cs) in enumerate(variants, start=1)
    ]
    return pl.DataFrame(
        rows,
        schema={
            "locus_id": pl.String,
            "variant_id": pl.String,
            "pip": pl.Float64,
            "in_cs95": pl.Boolean,
            "rank": pl.UInt32,
        },
        orient="row",
    )


def test_card_selection_rules():
    post = posterior_frame(
        {
            "L1": [(0.60, True), (0.25, True), (0.08, True), (0.07, False)],  # (pip, in_cs95)
            "L2": [(0.09, True), (0.08, True), (0.07, True), (0.06, True)],
        }
    )
    sel = select_card_variants(post)
    assert sel.filter(pl.col("locus_id") == "L1")["pip"].to_list() == [0.60, 0.25]
    l2 = sel.filter(pl.col("locus_id") == "L2")
    assert l2["pip"].to_list() == [0.09, 0.08, 0.07] and l2["card_reason"].unique().to_list() == [
        "top3"
    ]


def test_card_cap_keeps_highest_pip():
    post = posterior_frame({f"L{i}": [(0.5 + i / 2000, True)] for i in range(600)})
    sel = select_card_variants(post, max_cards=500)
    assert sel.height == 500 and sel["pip"].min() == pytest.approx(0.5 + 100 / 2000)


def test_columns_and_the_limit_of_min_pip():
    post = posterior_frame({"L1": [(0.1, True), (0.099, True)], "L2": [(0.9, False)]})
    sel = select_card_variants(post)
    assert sel.columns == ["locus_id", "variant_id", "pip", "rank", "card_reason"]
    assert sel.select("variant_id", "card_reason").rows() == [
        ("L1:v01", "cs95_pip"),  # exactly min_pip counts
        ("L2:v01", "top3"),  # outside the credible set, so the locus has no cs95_pip variant
    ]


def test_ties_go_by_variant_id_in_any_row_order():
    post = posterior_frame({"L2": [(0.2, False)] * 5, "L1": [(0.2, True)] * 2})
    for table in (post, post.reverse()):
        assert select_card_variants(table)["variant_id"].to_list() == [
            "L1:v01",
            "L1:v02",
            "L2:v01",
            "L2:v02",
            "L2:v03",
        ]
        assert select_card_variants(table, max_cards=3)["variant_id"].to_list() == [
            "L1:v01",
            "L1:v02",
            "L2:v01",
        ]


def test_no_loci_gives_an_empty_table():
    sel = select_card_variants(posterior_frame({}))
    assert sel.height == 0 and sel.columns[-1] == "card_reason"


@pytest.mark.parametrize(
    "limits",
    [{"max_cards": -1}, {"min_pip": -0.1}, {"min_pip": 1.1}, {"min_pip": float("nan")}],
)
def test_limits_out_of_range_are_refused(limits: dict[str, Any]):
    name = next(iter(limits))
    with pytest.raises(ValueError, match=name):
        select_card_variants(posterior_frame({"L1": [(0.5, True)]}), **limits)
    with pytest.raises(ValidationError, match=name):
        CardsConfig.model_validate(limits)


def test_limits_at_the_ends_of_their_range_are_taken():
    post = posterior_frame({"L1": [(1.0, True), (0.0, True)]})
    assert select_card_variants(post, max_cards=0).height == 0
    assert select_card_variants(post, min_pip=0.0).height == 2
    assert select_card_variants(post, min_pip=1.0).height == 1
    for limits in ({"max_cards": 0}, {"min_pip": 0.0}, {"min_pip": 1.0}):
        CardsConfig.model_validate(limits)
