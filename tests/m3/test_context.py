# The test bodies from the task brief are kept verbatim and leave parameters unannotated.
# pyright: reportMissingParameterType=false, reportUnknownParameterType=false
# pyright: reportUnknownArgumentType=false, reportUnknownVariableType=false
"""Tests of the observed context (stage ``m3``)."""

import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest

from epispectra.bundle.manifest import BundleError
from epispectra.bundle.reader import Bundle
from epispectra.config import config_hash, load_config
from epispectra.m3.context import (
    AUTO_MIN_LOCI,
    SECTIONS,
    annotate_context,
    choose_groups,
    group_enrichment,
    group_mark_means,
    inputs,
    run,
)
from epispectra.panel.traits import HOLDOUT_CHROMS
from epispectra.pipeline import RunContext
from epispectra.provenance import sha256_file
from epispectra.schemas import M3_CONTEXT
from tests.conftest import variant_at, write_cfg
from tests.fixtures.mini_bundle import MiniBundle


def ctx_at(mini, key, groups):
    chrom, pos = mini.spots[key]
    return annotate_context(variant_at(chrom, pos), Bundle(mini.root), groups).row(0, named=True)


def bf_with_causals_in(
    mini: MiniBundle, group: str | None, n_loci: int, seed: int
) -> pl.DataFrame:
    """An ``m1_bf`` frame of loci with 20 variants in cCREs and 10 between them.

    One variant of each locus has ``alpha_uniform`` 0.9 and the others share the rest.
    It is drawn from the variants in cCREs that are active in ``group``, or from all
    variants of the locus if ``group`` is None.
    """
    rng = np.random.default_rng(seed)
    bundle = Bundle(mini.root)
    ccre = bundle.ccre()
    signal = bundle.group_signal([group or "b_cell"])
    active = set(
        signal.filter((pl.col("q_access") >= 128) | (pl.col("q_h3k27ac") >= 128))["ccre_idx"]
    )
    rows: list[dict[str, object]] = []
    for locus in range(n_loci):
        picked = ccre[rng.choice(ccre.height, size=30, replace=False)]
        places: list[tuple[str, int, bool]] = []
        for number, (idx, chrom, start) in enumerate(
            picked.select("ccre_idx", "chrom", "start").iter_rows()
        ):
            if number < 20:
                places.append((chrom, start + 1, idx in active))
            else:
                places.append((chrom, start - 500, False))
        choices = [i for i, place in enumerate(places) if group is None or place[2]]
        # With some seeds a locus has no active cCRE; its causal is then any variant.
        causal = int(rng.choice(choices or len(places)))
        for i, (chrom, pos, _) in enumerate(places):
            rows.append(
                {
                    "locus_id": f"locus{locus:03d}",
                    "variant_id": f"{chrom}:{pos}:A:C",
                    "chrom": chrom,
                    "pos": pos,
                    "log_bf": 0.0,
                    "alpha_uniform": 0.9 if i == causal else 0.1 / (len(places) - 1),
                }
            )
    return pl.DataFrame(rows)


# --- annotate_context ---------------------------------------------------------


def test_ctx_active_by_group(mini):
    assert ctx_at(mini, "active_enhancer", ["b_cell"])["ctx_active"] == 1.0
    assert ctx_at(mini, "active_enhancer", ["hepatocyte"])["ctx_active"] == 0.0
    assert ctx_at(mini, "active_enhancer", ["all"])["ctx_active"] == 1.0
    r = ctx_at(mini, "no_ccre", ["b_cell"])
    assert r["ctx_active"] == 0.0 and r["ccre_id"] is None and r["q_access"] is None


def test_group_mark_means_are_the_values_of_the_context_table(mini):
    bundle = Bundle(mini.root)
    for groups in (["b_cell"], ["b_cell", "t_cell"], ["all"]):
        row = ctx_at(mini, "active_promoter", groups)
        idx = bundle.ccre().filter(pl.col("ccre_id") == row["ccre_id"])["ccre_idx"]
        means = group_mark_means(bundle, idx, groups, ("access", "h3k27ac"))
        assert means.columns == ["q_access", "q_h3k27ac"] and means.height == 1
        assert means["q_access"][0] == pytest.approx(row["q_access"])
        assert means["q_h3k27ac"][0] == pytest.approx(row["q_h3k27ac"])
    with pytest.raises(BundleError):
        group_mark_means(bundle, idx, ["no_such_group"])


def test_union_is_biosample_weighted_mean(mini):
    b = Bundle(mini.root); g = {r["group"]: r for r in b.groups().iter_rows(named=True)}  # noqa: E702
    qb, qt = ctx_at(mini, "active_promoter", ["b_cell"])["q_access"], ctx_at(mini, "active_promoter", ["t_cell"])["q_access"]
    nb, nt = g["b_cell"]["n_access"], g["t_cell"]["n_access"]
    assert ctx_at(mini, "active_promoter", ["b_cell", "t_cell"])["q_access"] == pytest.approx((qb * nb + qt * nt) / (nb + nt))


def test_columns_and_one_row_per_variant(mini, synth_m0):
    out = annotate_context(synth_m0, Bundle(mini.root), ["b_cell"])
    assert out.columns[:13] == list(M3_CONTEXT) and out.height == synth_m0.height
    assert out["ctx_active"].is_between(0, 1).all()


def test_unknown_group_fails_before_compute(mini, synth_m0):                # Review Focus 5
    with pytest.raises(BundleError, match="b_cell"):
        annotate_context(synth_m0, Bundle(mini.root), ["bcell"])


def test_rows_keep_the_input_order(mini, synth_m0):
    bundle = Bundle(mini.root)
    shuffled = synth_m0.sample(fraction=1.0, shuffle=True, seed=3)
    out = annotate_context(shuffled, bundle, ["b_cell"])
    assert out["variant_id"].to_list() == shuffled["variant_id"].to_list()
    ordered = annotate_context(synth_m0, bundle, ["b_cell"])
    assert out.sort("variant_id").equals(ordered.sort("variant_id"))
    assert 0 < out["ccre_id"].count() < out.height


def test_marks_classes_and_counts_at_a_ccre(mini):
    r = ctx_at(mini, "active_promoter", ["b_cell"])
    assert r["ccre_class"] == "PLS" and r["ccre_id"].startswith("EH38MINI")
    for mark in ("access", "h3k27ac", "h3k4me1", "h3k4me3", "h3k27me3", "ctcf"):
        assert r[f"q_{mark}"] == 230 / 255
    assert r["n_biosamples_in_group"] == 3
    assert ctx_at(mini, "no_ccre", ["b_cell", "t_cell"])["n_biosamples_in_group"] == 5
    assert ctx_at(mini, "no_ccre", ["all"])["n_biosamples_in_group"] == 6


def test_all_with_other_names_is_all(mini):
    """``all`` already holds every biosample, so no other group adds to it."""
    alone = ctx_at(mini, "linked_elsewhere", ["all"])
    assert alone["q_access"] == 204 / 255 and alone["n_biosamples_in_group"] == 6
    assert ctx_at(mini, "linked_elsewhere", ["b_cell", "all"]) == alone
    assert ctx_at(mini, "linked_elsewhere", ["b_cell"]) != alone


def test_null_mark_is_left_out_of_the_weighted_mean(mini):
    """No hepatocyte biosample has H3K27me3."""
    assert ctx_at(mini, "active_enhancer", ["hepatocyte"])["q_h3k27me3"] is None
    union = ctx_at(mini, "active_enhancer", ["b_cell", "hepatocyte"])
    assert union["q_h3k27me3"] == 1.0
    assert union["q_access"] == 3 / 4


def _blank(mini: MiniBundle, ccre_id: str, marks: Sequence[str]) -> None:
    """Set the marks of one cCRE to null in every group of the bundle."""
    idx = Bundle(mini.root).ccre().filter(ccre_id=ccre_id)["ccre_idx"].item()
    path = mini.root / "ccre_group_signal.parquet"
    here = pl.col("ccre_idx") == idx
    pl.read_parquet(path.read_bytes()).with_columns(  # bytes: the same file is written below
        pl.when(~here).then(f"q_{mark}").alias(f"q_{mark}") for mark in marks
    ).write_parquet(path)


def test_ctx_active_with_one_or_no_measured_mark(mini):
    ccre_id = ctx_at(mini, "active_promoter", ["b_cell"])["ccre_id"]
    _blank(mini, ccre_id, ["h3k27ac"])
    one = ctx_at(mini, "active_promoter", ["b_cell"])
    assert one["q_h3k27ac"] is None and one["ctx_active"] == 230 / 255
    _blank(mini, ccre_id, ["access"])
    none = ctx_at(mini, "active_promoter", ["b_cell"])
    assert none["ccre_id"] == ccre_id and none["ctx_active"] == 0.0


def test_a_ref_allele_on_a_ccre_edge(mini):
    """``[pos - 1, pos - 1 + len(ref))`` against half-open cCREs."""
    bundle = Bundle(mini.root)
    table = bundle.ccre().filter(chrom="chr1").sort("start")
    first, second, third = (table.row(i, named=True) for i in (10, 11, 12))

    def hit(start0: int, end0: int) -> str | None:
        variant = variant_at("chr1", start0 + 1, ref="A" * (end0 - start0))
        return annotate_context(variant, bundle, ["b_cell"])["ccre_id"].item()

    assert hit(first["start"] - 3, first["start"]) is None
    assert hit(first["start"] - 3, first["start"] + 1) == first["ccre_id"]
    assert hit(first["end"] - 1, first["end"]) == first["ccre_id"]
    assert hit(first["end"], first["end"] + 5) is None
    # Two cCREs: the longer overlap wins, and of equal ones the smaller start.
    assert hit(first["end"] - 10, second["start"] + 10) == first["ccre_id"]
    assert hit(first["end"] - 10, second["start"] + 11) == second["ccre_id"]
    assert hit(first["end"] - 11, second["start"] + 10) == first["ccre_id"]
    # A cCRE between the two ends that is covered whole.
    assert hit(first["end"] - 5, third["start"] + 5) == second["ccre_id"]


def test_top_biosamples_in_rank_order_over_the_whole_bundle(mini):
    bundle = Bundle(mini.root)
    ccre_id = ctx_at(mini, "active_enhancer", ["b_cell"])["ccre_id"]
    idx = bundle.ccre().filter(ccre_id=ccre_id)["ccre_idx"].item()
    ranked = bundle.top_biosamples().filter(ccre_idx=idx).sort("rank")
    names = dict(bundle.biosamples().select("biosample_idx", "biosample_id").iter_rows())
    expected = [names[i] for i in ranked["biosample_idx"]]
    assert len(expected) == 3
    # The same list for a group none of whose biosamples is in it.
    assert ctx_at(mini, "active_enhancer", ["hepatocyte"])["top_biosamples"] == expected
    assert ctx_at(mini, "no_ccre", ["b_cell"])["top_biosamples"] is None


def test_compartment(mini):
    chrom, pos = mini.spots["active_enhancer"]
    assert ctx_at(mini, "active_enhancer", ["b_cell"])["compartment"] is None
    here, before = (pos - 1, pos + 10), (pos - 11, pos - 1)  # ``before`` ends at the base
    rows = [
        (chrom, *here, "b_cell", "A"),
        (chrom, *before, "b_cell", "B"),
        (chrom, *here, "t_cell", "A"),
        (chrom, *here, "hepatocyte", "B"),
    ]
    schema = ["chrom", "start", "end", "group", "compartment"]
    pl.DataFrame(rows, schema=schema, orient="row").write_parquet(
        mini.root / "compartments.parquet"
    )

    def compartment(groups: list[str], key: str = "active_enhancer") -> str | None:
        return ctx_at(mini, key, groups)["compartment"]

    assert compartment(["b_cell"]) == "A"
    assert compartment(["b_cell", "t_cell"]) == "A"
    assert compartment(["b_cell", "hepatocyte"]) == "mixed"
    assert compartment(["b_cell"], "no_ccre") is None
    assert compartment(["all"]) is None and compartment(["all", "b_cell"]) is None

    rows.append((chrom, *here, "all", "B"))
    pl.DataFrame(rows, schema=schema, orient="row").write_parquet(
        mini.root / "compartments.parquet"
    )
    assert compartment(["all"]) == "B"
    assert compartment(["b_cell"]) == "A"


def test_no_variant_gives_the_columns_and_types(mini):
    bundle = Bundle(mini.root)
    one = annotate_context(variant_at("chr1", 1), bundle, ["b_cell"])
    none = annotate_context(variant_at("chr1", 1).clear(), bundle, ["b_cell"])
    assert none.height == 0 and none.schema == one.schema
    assert list(none.schema) == list(M3_CONTEXT)
    assert none.schema["top_biosamples"] == pl.List(pl.String)


# --- group_enrichment and choose_groups ---------------------------------------


def test_auto_picks_planted_group_and_falls_back(mini):
    planted = bf_with_causals_in(mini, group="b_cell", n_loci=40, seed=1)   # causal을 b_cell 활성 cCRE에 심는다
    e = group_enrichment(planted, Bundle(mini.root))
    assert choose_groups("auto", e, Bundle(mini.root)) == (["b_cell"], ["context_auto_selected"])
    null = bf_with_causals_in(mini, group=None, n_loci=40, seed=1)          # causal을 균등하게 뽑는다
    assert choose_groups("auto", group_enrichment(null, Bundle(mini.root)), Bundle(mini.root)) == (["all"], ["context_unresolved"])


def test_enrichment_is_seeded(mini):
    bundle = Bundle(mini.root)
    bf = bf_with_causals_in(mini, group="b_cell", n_loci=12, seed=2)
    table = group_enrichment(bf, bundle, seed=7)
    assert table.equals(group_enrichment(bf, bundle, seed=7))
    assert table.equals(group_enrichment(bf.reverse(), bundle, seed=7))
    other = group_enrichment(bf, bundle, seed=8)
    assert other["enrichment"].equals(table["enrichment"])
    assert not other.select("ci_low", "ci_high").equals(table.select("ci_low", "ci_high"))
    assert table.columns == ["group", "enrichment", "ci_low", "ci_high", "select_low", "n_loci"]
    assert table["select_low"].drop_nulls().len() > 0
    assert table["group"].to_list() == ["b_cell", "hepatocyte", "t_cell"]
    assert table["n_loci"].to_list() == [12, 12, 12]


def _two_loci(mini: MiniBundle) -> pl.DataFrame:
    """Locus x: 0.8 on an active b_cell spot, 0.2 outside. Locus y: both outside."""
    places = [("x", "active_enhancer", 0.8), ("x", "no_ccre", 0.2)]
    places += [("y", "no_ccre", 0.5), ("y", "cds", 0.5)]
    rows = []
    for locus, key, alpha in places:
        chrom, pos = mini.spots[key]
        rows.append((locus, f"{chrom}:{pos}:A:C", chrom, pos, alpha))
    schema = ["locus_id", "variant_id", "chrom", "pos", "alpha_uniform"]
    return pl.DataFrame(rows, schema=schema, orient="row")


def test_enrichment_by_hand(mini):
    bundle = Bundle(mini.root)
    table = group_enrichment(_two_loci(mini), bundle)
    b_cell, hepatocyte, _ = table.iter_rows(named=True)
    # Means over the loci: posterior (0.8 + 0) / 2, fraction (1/2 + 0) / 2.
    assert b_cell["enrichment"] == pytest.approx(1.6)
    # A replicate without locus x has no active variant and is left out; the others hold
    # locus x once or twice and have the same ratio.
    assert (b_cell["ci_low"], b_cell["ci_high"]) == pytest.approx((1.6, 1.6))
    assert hepatocyte["enrichment"] is None
    assert hepatocyte["ci_low"] is None and hepatocyte["ci_high"] is None
    assert hepatocyte["n_loci"] == 2


def test_enrichment_takes_the_ref_allele_from_the_frame_or_the_id(mini):
    """A long allele that starts before the cCRE reaches into it."""
    bundle = Bundle(mini.root)
    chrom, pos = mini.spots["active_enhancer"]
    start = pos - 101  # 1-based; the cCRE starts at 0-based pos - 101
    schema = ["locus_id", "variant_id", "chrom", "pos", "alpha_uniform"]
    row = ("x", f"{chrom}:{start}:{'A' * 20}:C", chrom, start, 1.0)
    bf = pl.DataFrame([row], schema=schema, orient="row")
    assert group_enrichment(bf, bundle)["enrichment"][0] == 1.0
    short = bf.with_columns(ref=pl.lit("A"))
    assert group_enrichment(short, bundle)["enrichment"][0] is None


def test_enrichment_without_a_locus(mini):
    bundle = Bundle(mini.root)
    table = group_enrichment(_two_loci(mini).clear(), bundle)
    assert table["group"].to_list() == ["b_cell", "hepatocyte", "t_cell"]
    assert table["n_loci"].to_list() == [0, 0, 0]
    bounds = table.select("enrichment", "ci_low", "ci_high", "select_low")
    assert bounds.null_count().row(0) == (3, 3, 3, 3)
    assert table.schema == group_enrichment(_two_loci(mini), bundle).schema
    assert choose_groups("auto", table, bundle) == (["all"], ["context_unresolved"])


def _spot_loci(mini: MiniBundle, loci: Sequence[Sequence[tuple[str, float]]]) -> pl.DataFrame:
    """An ``m1_bf`` frame of loci given as (spot name, ``alpha_uniform``) pairs."""
    rows = []
    for number, places in enumerate(loci):
        for key, alpha in places:
            chrom, pos = mini.spots[key]
            rows.append((f"locus{number:03d}", f"{chrom}:{pos}:A:C", chrom, pos, alpha))
    schema = ["locus_id", "variant_id", "chrom", "pos", "alpha_uniform"]
    return pl.DataFrame(rows, schema=schema, orient="row")


def _on_the_enhancer(mini: MiniBundle, alphas: Sequence[float]) -> pl.DataFrame:
    """Loci with ``alpha`` on a variant that is active in b_cell only, the rest outside."""
    return _spot_loci(mini, [[("active_enhancer", a), ("no_ccre", 1 - a)] for a in alphas])


def _direct_select_low(
    bf: pl.DataFrame, bundle: Bundle, groups: Sequence[str], n_boot: int, seed: int
) -> dict[str, float]:
    """The definition of ``select_low`` written out; it holds the eligible groups only."""
    bf = bf.sort("locus_id", "variant_id").with_columns(ref=pl.lit("A"))
    n_loci = bf["locus_id"].n_unique()
    draws = np.random.default_rng(seed).integers(0, n_loci, size=(n_boot, n_loci))

    def se(a: Any, f: Any) -> float:
        return float(np.std(a / a.mean() - f / f.mean(), ddof=1) / np.sqrt(n_loci))

    logs, errors, deviations = {}, {}, []
    for group in groups:
        on = annotate_context(bf, bundle, [group])["ctx_active"] >= 0.5
        per_locus = (
            bf.with_columns(on=on)
            .group_by("locus_id")
            .agg((pl.col("alpha_uniform") * pl.col("on")).sum().alias("a"), f=pl.col("on").mean())
            .sort("locus_id")
        )
        a, f = per_locus["a"].to_numpy(), per_locus["f"].to_numpy()
        if a.sum() == 0 or any(a[d].sum() == 0 for d in draws):
            continue
        replicates = [np.log(a[d].mean() / f[d].mean()) for d in draws]
        if np.ptp(replicates) <= 1e-12 or se(a, f) <= 1e-12:
            continue
        logs[group] = np.log(a.mean() / f.mean())
        errors[group] = se(a, f)
        row = []
        for d, replicate in zip(draws, replicates, strict=True):
            difference, spread = replicate - logs[group], se(a[d], f[d])
            if spread > 1e-12:
                row.append(difference / spread)
            else:  # the limit of the ratio
                row.append(np.inf if difference > 1e-12 else -np.inf if difference < -1e-12 else 0)
        deviations.append(row)
    maxima = np.sort(np.max(deviations, axis=0))
    position = 0.975 * (n_boot - 1)
    below, above = maxima[int(np.floor(position))], maxima[int(np.ceil(position))]
    if not (np.isfinite(below) and np.isfinite(above)):
        return dict.fromkeys(logs, 0.0)
    c = below + (above - below) * (position - np.floor(position))
    return {group: float(np.exp(logs[group] - c * errors[group])) for group in logs}


def test_select_low_of_one_eligible_group(mini):
    bundle = Bundle(mini.root)
    bf = _on_the_enhancer(mini, [0.9, 0.5, 0.8, 0.3, 0.7, 0.6, 0.95, 0.2, 0.85, 0.4, 0.75])
    table = group_enrichment(bf, bundle, n_boot=500, seed=3)
    b_cell, hepatocyte, t_cell = table.iter_rows(named=True)
    assert hepatocyte["select_low"] is None and t_cell["select_low"] is None
    expected = _direct_select_low(bf, bundle, ["b_cell"], 500, 3)["b_cell"]
    assert b_cell["select_low"] == pytest.approx(expected)


def test_select_low_takes_one_maximum_over_the_groups(mini):
    bundle = Bundle(mini.root)
    bf = bf_with_causals_in(mini, None, n_loci=60, seed=5)
    table = group_enrichment(bf, bundle, n_boot=300, seed=5)
    expected = _direct_select_low(bf, bundle, table["group"].to_list(), 300, 5)
    assert len(expected) == 3
    assert dict(table.select("group", "select_low").iter_rows()) == pytest.approx(expected)


def test_select_low_is_null_with_a_replicate_of_zero(mini):
    # Every locus has an active variant; the posterior on it is zero in the second one.
    table = group_enrichment(_on_the_enhancer(mini, [0.8, 0.0]), Bundle(mini.root))
    b_cell = table.row(0, named=True)
    assert b_cell["enrichment"] == pytest.approx(0.8) and b_cell["ci_low"] == 0.0
    assert b_cell["select_low"] is None


def test_select_low_is_null_for_a_ratio_that_is_constant_up_to_rounding(mini):
    """No causal is active in t_cell here, and the other variants have equal shares."""
    bundle = Bundle(mini.root)
    table = group_enrichment(bf_with_causals_in(mini, None, n_loci=40, seed=109), bundle)
    t_cell = table.row(by_predicate=pl.col("group") == "t_cell", named=True)
    assert t_cell["ci_high"] - t_cell["ci_low"] < 1e-12
    assert t_cell["select_low"] is None
    assert table["select_low"].null_count() == 1


def test_select_low_keeps_a_group_with_a_replicate_without_spread(mini):
    """A resample with no causal active in b_cell has a zero standard error."""
    bundle = Bundle(mini.root)
    bf = bf_with_causals_in(mini, None, n_loci=40, seed=109)
    table = group_enrichment(bf, bundle)
    expected = _direct_select_low(bf, bundle, table["group"].to_list(), 2000, 20270101)
    assert sorted(expected) == ["b_cell", "hepatocyte"]
    got = dict(table.select("group", "select_low").drop_nulls().iter_rows())
    assert got == pytest.approx(expected)
    assert 0 < got["b_cell"] < 1


def test_select_low_is_null_with_a_zero_standard_error(mini):
    # Equal loci: the standard error of the estimate is zero.
    table = group_enrichment(_on_the_enhancer(mini, [0.7] * 12), Bundle(mini.root))
    b_cell = table.row(0, named=True)
    assert b_cell["enrichment"] == pytest.approx(1.4) and b_cell["select_low"] is None


def test_select_low_is_zero_when_the_critical_value_is_infinite(mini):
    """With three loci, over 2.5% of resamples repeat the strongest one three times."""
    bundle = Bundle(mini.root)
    bf = _on_the_enhancer(mini, [0.9, 0.6, 0.3])
    table = group_enrichment(bf, bundle)
    assert table["select_low"].to_list() == [0.0, None, None]
    assert _direct_select_low(bf, bundle, ["b_cell"], 2000, 20270101) == {"b_cell": 0.0}


def _enrichment(*rows: tuple[str, float | None, float | None]) -> pl.DataFrame:
    """A table of (group, enrichment, select_low) rows over 40 loci."""
    return pl.DataFrame(
        [(*row, 40) for row in rows],
        schema={
            "group": pl.String,
            "enrichment": pl.Float64,
            "select_low": pl.Float64,
            "n_loci": pl.UInt32,
        },
        orient="row",
    )


def test_choose_groups(mini):
    bundle = Bundle(mini.root)
    table = _enrichment(("b_cell", 2.0, 1.1), ("hepatocyte", 3.0, 1.0), ("t_cell", 2.5, 1.2))
    assert choose_groups("auto", table, bundle) == (["t_cell"], ["context_auto_selected"])
    tied = _enrichment(("t_cell", 2.0, 1.5), ("b_cell", 2.0, 1.1))
    assert choose_groups("auto", tied, bundle) == (["b_cell"], ["context_auto_selected"])
    assert choose_groups("all", table, bundle) == (["all"], [])
    assert choose_groups(["t_cell", "b_cell"], table, bundle) == (["b_cell", "t_cell"], [])
    nothing = _enrichment(("b_cell", None, None), ("t_cell", 5.0, 0.9))
    assert choose_groups("auto", nothing, bundle) == (["all"], ["context_unresolved"])
    empty = _enrichment(("b_cell", 2.0, 1.1)).clear()
    assert choose_groups("auto", empty, bundle) == (["all"], ["context_unresolved"])
    with pytest.raises(BundleError, match="b_cell"):
        choose_groups(["bcell"], table, bundle)


def test_a_list_with_all_is_all(mini):
    bundle = Bundle(mini.root)
    table = _enrichment(("b_cell", 2.0, 1.1))
    assert choose_groups(["t_cell", "all"], table, bundle) == (["all"], [])
    with pytest.raises(BundleError, match="b_cell"):
        choose_groups(["all", "bcell"], table, bundle)


def test_auto_needs_ten_loci(mini):
    bundle = Bundle(mini.root)
    assert AUTO_MIN_LOCI == 10
    for n_loci, expected in (
        (9, (["all"], ["context_unresolved"])),
        (10, (["b_cell"], ["context_auto_selected"])),
    ):
        table = group_enrichment(bf_with_causals_in(mini, "b_cell", n_loci, seed=1), bundle)
        assert table.row(0, named=True)["select_low"] > 1  # the signal is there either way
        assert choose_groups("auto", table, bundle) == expected


def _auto_choice(mini: MiniBundle, group: str | None, seed: int) -> list[str]:
    bundle = Bundle(mini.root)
    table = group_enrichment(bf_with_causals_in(mini, group, n_loci=40, seed=seed), bundle)
    return choose_groups("auto", table, bundle)[0]


def test_auto_rarely_selects_without_a_signal(mini):
    selected = [seed for seed in range(40) if _auto_choice(mini, None, seed) != ["all"]]
    assert len(selected) <= 2, selected


def test_auto_selects_a_planted_group_with_other_seeds(mini):
    assert [_auto_choice(mini, "b_cell", seed) for seed in range(5)] == [["b_cell"]] * 5


# --- run ------------------------------------------------------------------------


def _context(tmp_path: Path, mini: MiniBundle, bf: pl.DataFrame, groups: Any) -> RunContext:
    cfg = load_config(
        write_cfg(tmp_path, reference={"bundle": str(mini.root)}, context={"groups": groups})
    )
    ctx = RunContext(cfg=cfg, run_dir=tmp_path / "run", log=logging.getLogger("test_m3"))
    columns = ("locus_id", "variant_id", "chrom", "pos", "log_bf", "alpha_uniform")
    ctx.write("m1_bf.parquet", bf, columns)
    # M0 also holds variants that are in no locus.
    rows = [variant_at(chrom, pos) for chrom, pos in bf.select("chrom", "pos").unique().rows()]
    m0 = pl.concat([variant_at("chr8", 5), *rows])
    ctx.write("m0_variants.parquet", m0, m0.columns)
    return ctx


def test_run_writes_the_tables_and_the_record(tmp_path, mini):
    bf = bf_with_causals_in(mini, group="b_cell", n_loci=40, seed=1)
    ctx = _context(tmp_path, mini, bf, "auto")
    record = run(ctx)

    context = pl.read_parquet(ctx.path("m3_context.parquet"))
    assert context.columns == list(M3_CONTEXT)
    assert context["variant_id"].to_list() == bf["variant_id"].to_list()
    assert context.equals(
        annotate_context(
            bf.with_columns(ref=pl.lit("A")), Bundle(mini.root), ["b_cell"]
        )
    )
    enrichment = pl.read_parquet(ctx.path("m3_enrichment.parquet"))
    covered = bf.filter(~pl.col("chrom").is_in(HOLDOUT_CHROMS))
    assert covered.height < bf.height
    assert enrichment.equals(
        group_enrichment(covered, Bundle(mini.root), seed=ctx.cfg.runtime.seed)
    )
    assert ctx.read_json("m3_groups.json") == {
        "requested": "auto",
        "groups": ["b_cell"],
        "flags": ["context_auto_selected"],
        "enrichment": {"excluded_chroms": ["chr8", "chr22"], "n_loci": 40, "n_loci_run": 40},
    }

    assert record.stage == "m3" and record.status == "ok"
    files = inputs(ctx)
    assert files == {
        "m1_bf": ctx.path("m1_bf.parquet"),
        "m0_variants": ctx.path("m0_variants.parquet"),
        "bundle_manifest": mini.root / "bundle_manifest.json",
    }
    assert record.input_hashes == {name: sha256_file(path) for name, path in files.items()}
    assert SECTIONS == ("context", "reference")
    assert record.config_hash == config_hash(ctx.cfg, SECTIONS)
    assert record.outputs == {
        name: sha256_file(ctx.path(name))
        for name in ("m3_context.parquet", "m3_enrichment.parquet", "m3_groups.json")
    }
    assert record.rows == {"m3_context.parquet": 1200, "m3_enrichment.parquet": 3}
    assert record.warnings == ["context_auto_selected"]
    assert not (ctx.run_dir / "stages").exists()


def test_run_with_named_groups_still_writes_the_enrichment(tmp_path, mini):
    ctx = _context(tmp_path, mini, _two_loci(mini).with_columns(log_bf=pl.lit(0.0)), ["t_cell"])
    record = run(ctx)
    assert record.warnings == []
    assert "select_low" in pl.read_parquet(ctx.path("m3_enrichment.parquet")).columns
    assert ctx.read_json("m3_groups.json") == {
        "requested": ["t_cell"],
        "groups": ["t_cell"],
        "flags": [],
        "enrichment": {"excluded_chroms": [], "n_loci": 2, "n_loci_run": 2},
    }
    assert pl.read_parquet(ctx.path("m3_enrichment.parquet")).height == 3


def test_run_records_a_list_with_all_as_all(tmp_path, mini):
    bf = _two_loci(mini).with_columns(log_bf=pl.lit(0.0))
    ctx = _context(tmp_path, mini, bf, ["b_cell", "all"])
    run(ctx)
    assert ctx.read_json("m3_groups.json") == {
        "requested": ["b_cell", "all"],
        "groups": ["all"],
        "flags": [],
        "enrichment": {"excluded_chroms": [], "n_loci": 2, "n_loci_run": 2},
    }


def _loci_by_chrom(mini: MiniBundle, enriched: Sequence[str], n_loci: int = 15) -> pl.DataFrame:
    """``n_loci`` loci on each of four chromosomes, every locus on one of them.

    The posterior sits on an element that is active in b_cell only for the chromosomes in
    ``enriched``, and between the elements for the others.
    """
    bundle = Bundle(mini.root)
    strong = (pl.col("q_access") >= 128) | (pl.col("q_h3k27ac") >= 128)
    active = bundle.group_signal(["b_cell"]).filter(strong)["ccre_idx"]
    other = bundle.group_signal(["hepatocyte", "t_cell"]).filter(strong)["ccre_idx"]
    rows: list[tuple[object, ...]] = []
    for chrom in ("chr1", "chr2", "chr8", "chr22"):
        ccre = bundle.ccre().filter(pl.col("chrom") == chrom)
        on = ccre.filter(pl.col("ccre_idx").is_in(list(set(active) - set(other))))["start"].to_list()
        assert len(on) >= n_loci
        for i, start in enumerate(on[:n_loci]):
            inside = 0.6 + 0.02 * i if chrom in enriched else 0.01 + 0.002 * i
            outside = [(start - 500 - 10 * k, (1 - inside) / 4) for k in range(4)]
            places = [(start + 1, inside), *outside]
            rows += [
                (f"{chrom}_{i}", f"{chrom}:{p}:A:C", chrom, p, 0.0, alpha) for p, alpha in places
            ]
    names = ["locus_id", "variant_id", "chrom", "pos", "log_bf", "alpha_uniform"]
    return pl.DataFrame(rows, schema=names, orient="row")


@pytest.mark.parametrize(
    ("enriched", "groups", "flag"),
    [
        (("chr8", "chr22"), ["all"], "context_unresolved"),
        (("chr1", "chr2"), ["b_cell"], "context_auto_selected"),
    ],
)
def test_auto_takes_no_signal_from_the_held_out_chromosomes(tmp_path, mini, enriched, groups, flag):
    bf = _loci_by_chrom(mini, enriched)
    bundle = Bundle(mini.root)
    # Over all four chromosomes the signal decides, wherever it lies.
    assert choose_groups("auto", group_enrichment(bf, bundle), bundle)[0] == ["b_cell"]
    ctx = _context(tmp_path, mini, bf, "auto")
    run(ctx)
    found = ctx.read_json("m3_groups.json")
    assert found["groups"] == groups and found["flags"] == [flag]
    assert found["enrichment"] == {
        "excluded_chroms": ["chr8", "chr22"],
        "n_loci": 30,
        "n_loci_run": 60,
    }
    table = pl.read_parquet(ctx.path("m3_enrichment.parquet"))
    assert set(table["n_loci"]) == {30}
    # Every variant gets its annotation all the same.
    assert pl.read_parquet(ctx.path("m3_context.parquet")).height == bf.height


@pytest.mark.parametrize("groups", [["b_cell"], "all"])
def test_named_groups_keep_every_locus_in_the_table(tmp_path, mini, groups):
    bf = _loci_by_chrom(mini, ("chr8",))
    ctx = _context(tmp_path, mini, bf, groups)
    run(ctx)
    table = pl.read_parquet(ctx.path("m3_enrichment.parquet"))
    assert table.equals(group_enrichment(bf, Bundle(mini.root), seed=ctx.cfg.runtime.seed))
    scope = ctx.read_json("m3_groups.json")["enrichment"]
    assert scope == {"excluded_chroms": [], "n_loci": 60, "n_loci_run": 60}


def test_the_ten_loci_of_auto_are_counted_without_the_held_out_ones(tmp_path, mini):
    bf = _loci_by_chrom(mini, ("chr1", "chr2", "chr8", "chr22"), n_loci=15)
    few = bf.filter(pl.col("chrom").is_in(HOLDOUT_CHROMS) | pl.col("locus_id").is_in([f"chr1_{i}" for i in range(9)]))
    ctx = _context(tmp_path, mini, few, "auto")
    assert run(ctx).warnings == ["context_unresolved"]
    assert ctx.read_json("m3_groups.json")["enrichment"]["n_loci"] == 9


def test_run_without_a_kept_locus(tmp_path, mini):
    empty = _two_loci(mini).with_columns(log_bf=pl.lit(0.0)).clear()
    ctx = _context(tmp_path, mini, empty, "auto")
    record = run(ctx)
    assert record.status == "ok" and record.warnings == ["context_unresolved"]
    assert ctx.read_json("m3_groups.json")["groups"] == ["all"]
    context = pl.read_parquet(ctx.path("m3_context.parquet"))
    one = annotate_context(variant_at("chr1", 1), Bundle(mini.root), ["all"])
    assert context.height == 0 and context.schema == one.schema
    enrichment = pl.read_parquet(ctx.path("m3_enrichment.parquet"))
    assert enrichment["n_loci"].to_list() == [0, 0, 0]
    assert enrichment["enrichment"].null_count() == 3
    assert record.rows == {"m3_context.parquet": 0, "m3_enrichment.parquet": 3}


def test_run_rejects_an_unknown_group_before_reading_the_tables(tmp_path, mini):
    ctx = _context(tmp_path, mini, _two_loci(mini).with_columns(log_bf=pl.lit(0.0)), ["bcell"])
    ctx.path("m1_bf.parquet").write_bytes(b"not a table")
    with pytest.raises(BundleError, match="b_cell"):
        run(ctx)
    assert not ctx.path("m3_context.parquet").exists()


def test_run_fails_for_a_variant_that_m0_lacks(tmp_path, mini):
    ctx = _context(tmp_path, mini, _two_loci(mini).with_columns(log_bf=pl.lit(0.0)), "all")
    ctx.write("m0_variants.parquet", variant_at("chr8", 5), ("variant_id", "ref"))
    with pytest.raises(ValueError, match="m0_variants"):
        run(ctx)
