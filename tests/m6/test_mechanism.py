"""Mechanism class, strong sequence effects and TF hits of a variant."""

from __future__ import annotations

import itertools
from collections.abc import Iterable, Iterator, Sequence
from typing import Any

import polars as pl
import pytest

from epispectra.config import Thresholds
from epispectra.m6.mechanism import (
    CLASSES,
    MechanismInputs,
    classify,
    conditions,
    strong_outputs,
    tf_hits,
)
from epispectra.schemas import M2_MOTIFS
from tests.conftest import tracks_frame


def powerset(iterable: Iterable[str]) -> Iterator[tuple[str, ...]]:
    """The recipe of the ``itertools`` documentation."""
    s = list(iterable)
    return itertools.chain.from_iterable(itertools.combinations(s, r) for r in range(len(s) + 1))


def motifs_frame(rows: Sequence[tuple[str, list[str], str]]) -> pl.DataFrame:
    """``m2_motifs`` rows of one variant from ``(motif_id, tf_names, change)``."""
    schema: dict[str, pl.DataType | type[pl.DataType]] = {
        "variant_id": pl.String,
        "motif_id": pl.String,
        "tf_names": pl.List(pl.String),
        "change": pl.String,
        "score_ref": pl.Float64,
        "score_alt": pl.Float64,
        "strand": pl.String,
        "offset": pl.Int64,
        "source": pl.String,
    }
    assert tuple(schema) == M2_MOTIFS
    records = [
        ("chr1:1:A:C", motif_id, names, change, 1.0, 9.0, "+", 0, "local_scan")
        for motif_id, names, change in rows
    ]
    return pl.DataFrame(records, schema=schema, orient="row")


THR = Thresholds()
GRID = itertools.product(
    [False, True],
    [False, True],
    [None, "PLS", "pELS", "dELS", "CA-CTCF"],
    [0.0, 0.49, 0.5, 1.0],
    [0.0, 0.3, 0.9, 1.0],
    map(frozenset, powerset(("accessibility", "histone", "expression", "splicing"))),
    [(), (("SPI1", "b_cell"),)],
)


def test_exactly_one_class_on_full_grid():  # spec test 15, 10,240 combinations
    for args in GRID:
        x = MechanismInputs(*args)
        c = conditions(x, THR)
        assert list(c) == list(CLASSES) and sum(c[k] for k in CLASSES[5:]) == 1
        assert classify(x, THR) == next(k for k in CLASSES if c[k])


@pytest.mark.parametrize(
    "kw, expected",
    [
        (dict(in_cds=True, near_splice=True, strong={"splicing"}), "coding"),
        (
            dict(near_splice=True, ccre_class="PLS", ctx_active=1.0, strong={"accessibility"}),
            "splicing",
        ),
        (dict(strong={"splicing"}), "splicing"),
        (
            dict(ccre_class="PLS", ctx_active=0.5, ag_impact=1.0, strong={"expression"}),
            "promoter_activity",
        ),
        (
            dict(ccre_class="dELS", ctx_active=0.5, ag_impact=1.0, strong={"histone"}),
            "enhancer_activity",
        ),
        (
            dict(
                ccre_class="dELS",
                ctx_active=0.49,
                ag_impact=1.0,
                strong={"histone"},
                tf_hits=(("SPI1", "hepatocyte"),),
            ),
            "tf_binding",
        ),
        (
            dict(ccre_class="dELS", ctx_active=0.49, ag_impact=1.0, strong={"histone"}),
            "predicted_only",
        ),
        (
            dict(ccre_class="CA-CTCF", ctx_active=0.8, ag_impact=0.2, strong={"accessibility"}),
            "effect_in_active_element",
        ),
        (dict(ccre_class="dELS", ctx_active=0.8), "context_only"),
        (dict(), "unexplained"),
    ],
)
def test_class_precedence(kw: dict[str, Any], expected: str):
    kw = {**kw, "strong": frozenset(kw.get("strong", ()))}
    assert classify(MechanismInputs(**kw), THR) == expected


def test_conditions_use_the_given_active_threshold():
    x = MechanismInputs(ccre_class="pELS", ctx_active=0.6, strong=frozenset({"histone"}))
    assert classify(x, THR) == "enhancer_activity"
    assert classify(x, Thresholds(active=0.7)) == "unexplained"


# tracks_frame rows: (output_type, biosample, quantile_score, in_context, selected_by[, target])
def test_strong_outputs_in_context_and_fallback():
    tr = tracks_frame(
        [
            ("accessibility", "b_cell", 0.995, True, "context"),
            ("histone", "b_cell", 0.98, True, "context"),
            ("histone", "hepatocyte", -0.999, False, "top20,top_output"),
            ("expression", "hepatocyte", 0.992, False, "top_output"),
        ]
    )
    strong, fallback = strong_outputs(tr, ag_impact=1.0, groups_resolved=True, thr=THR)
    assert strong == {"accessibility", "expression"} and fallback == {"expression"}


def test_strong_outputs_without_resolved_groups():
    tr = tracks_frame(
        [
            ("accessibility", "b_cell", 0.5, True, "context"),
            ("splicing", "b_cell", 0.995, True, "top_output"),
        ]
    )
    assert strong_outputs(tr, 0.9, False, THR)[0] == {
        "accessibility",
        "histone",
        "expression",
        "splicing",
    }
    assert strong_outputs(tr, 0.89, False, THR)[0] == {"splicing"}


def test_unresolved_groups_judge_splicing_by_its_top_output_only():
    tr = tracks_frame(
        [
            ("splicing", "b_cell", 0.999, True, "context,top20"),
            ("splicing", "b_cell", 0.5, True, "context,top_output"),
            ("tf_binding", "b_cell", 0.999, True, "top_output", "SPI1"),
        ]
    )
    assert strong_outputs(tr, 0.0, False, THR) == (frozenset(), frozenset())


def test_strong_counts_the_threshold_itself_and_the_negative_side():
    # The stored type is Float32, in which 0.99 is not the Float64 0.99.
    tr = tracks_frame(
        [
            ("accessibility", "b_cell", -0.99, True, "context"),
            ("histone", "b_cell", 0.989, True, "context"),
        ]
    )
    assert strong_outputs(tr, 0.0, True, THR) == (frozenset({"accessibility"}), frozenset())
    wide = tr.with_columns(pl.Series("quantile_score", [-0.99, 0.989], dtype=pl.Float64))
    assert strong_outputs(wide, 0.0, True, THR)[0] == {"accessibility"}


@pytest.mark.parametrize("missing", [None, float("nan")])
def test_a_missing_quantile_is_never_strong_nor_stored_in_context(missing: float | None):
    tr = tracks_frame(
        [
            # Nothing of the context to judge by: the top_output track decides.
            ("accessibility", "b_cell", missing, True, "context"),
            ("accessibility", "hepatocyte", 0.5, False, "top_output"),
            # No quantile at all: the output is not judged.
            ("histone", "b_cell", missing, True, "context"),
        ]
    )
    assert strong_outputs(tr, 0.0, True, THR) == (frozenset(), frozenset({"accessibility"}))
    splicing = tracks_frame([("splicing", "b_cell", missing, True, "top_output")])
    assert strong_outputs(splicing, 0.0, False, THR) == (frozenset(), frozenset())


def test_strong_outputs_of_no_tracks():
    assert strong_outputs(tracks_frame([]), 0.0, True, THR) == (frozenset(), frozenset())
    assert strong_outputs(tracks_frame([]), 0.0, False, THR) == (frozenset(), frozenset())


def test_tf_hits_need_motif_change_and_strong_binding():
    tr = tracks_frame(
        [
            ("tf_binding", "hepatocyte", -0.995, False, "tf_strong", "SPI1"),
            ("tf_binding", "b_cell", 0.98, True, "context", "CTCF"),
            ("tf_binding", "b_cell", 0.999, True, "context,tf_strong", "GATA1"),
        ]
    )
    mo = motifs_frame(
        [
            ("MA0080.1", ["Spi1"], "gain"),
            ("MA0139.1", ["CTCF"], "loss"),
            ("MA0059.1", ["MAX", "MYC"], "gain"),
        ]
    )
    assert tf_hits(tr, mo, THR) == (("SPI1", "hepatocyte"),)


def test_tf_hits_are_sorted_and_unique_and_match_any_name_of_a_complex():
    rows: list[tuple[object, ...]] = [
        ("tf_binding", "monocyte", 0.999, False, "tf_strong", "MYC"),
        ("tf_binding", "b_cell", -0.99, False, "tf_strong", "MYC"),
        ("tf_binding", "b_cell", 0.999, False, "tf_strong", "MYC"),
        ("tf_binding", "b_cell", 0.999, False, "tf_strong", "Max"),
        ("tf_binding", "b_cell", None, True, "context", "MAX"),
        ("tf_binding", "b_cell", 0.999, True, "context", None),
        ("histone", "b_cell", 0.999, True, "context", "MAX"),
    ]
    mo = motifs_frame([("MA0059.1", ["MAX", "MYC"], "loss"), ("MA0058.1", ["MAX"], "gain")])
    expected = (("MYC", "b_cell"), ("MYC", "monocyte"), ("Max", "b_cell"))
    assert tf_hits(tracks_frame(rows), mo, THR) == expected
    assert tf_hits(tracks_frame(rows[::-1]), mo.reverse(), THR) == expected


def test_tf_hits_of_a_track_without_a_biosample_name():
    tr = tracks_frame([("tf_binding", None, 0.999, False, "tf_strong", "SPI1")])
    mo = motifs_frame([("MA0080.1", ["SPI1"], "gain")])
    assert tf_hits(tr, mo, THR) == (("SPI1", "unknown"),)


def test_tf_hits_without_motifs_or_tracks():
    tr = tracks_frame([("tf_binding", "b_cell", 0.999, True, "tf_strong", "SPI1")])
    assert tf_hits(tr, motifs_frame([]), THR) == ()
    assert tf_hits(tracks_frame([]), motifs_frame([("MA0080.1", ["SPI1"], "gain")]), THR) == ()
