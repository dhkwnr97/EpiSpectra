# The test bodies from the task brief are kept verbatim and leave parameters unannotated.
# pyright: reportMissingParameterType=false, reportUnknownParameterType=false
# pyright: reportUnknownArgumentType=false, reportUnknownVariableType=false
# pyright: reportOptionalSubscript=false
# ruff: noqa: B905, E702
"""Trait batches, the pooled fit and the files that it writes."""

import dataclasses
import functools
import json
import math
import subprocess
import sys

import numpy as np
import polars as pl
import pytest

from epispectra.bundle.reader import Bundle
from epispectra.config import LociConfig
from epispectra.core.eb import LocusBatch, mean_log_marginal
from epispectra.core.theta import LOCAL, LOOKUP, PRESPECIFIED, load_theta_frozen
from epispectra.m0.harmonize import REASONS
from epispectra.panel import fit as fit_module
from epispectra.panel.fit import M0Counts, build_trait_batch, fit_panel, validation_table
from epispectra.panel.report import write_panel_outputs
from epispectra.panel.traits import EST_CHROMS, VAL_CHROMS, load_panel_traits
from tests.conftest import variant_at
from tests.fixtures.simulate import simulate_batch
from tests.panel.conftest import CONTROL, make_trait

TRUE = {"ctx_active": 1.0, "e2g_linked": 0.4, "coding_splice": 2.0}
TRAITS = [make_trait("t0"), make_trait("t1", ancestry="EUR", build="hg19", case_fraction=0.2)]
VALIDATION = pl.DataFrame(
    {
        "trait_id": ["t0", "t1"],
        "n_loci": [5, 0],
        "mean_log_marginal_local": [1.5, float("nan")],
        "mean_log_marginal_uniform": [1.0, float("nan")],
        "diff": [0.5, float("nan")],
    }
)


def _batches(n_loci: int = 40) -> dict[str, LocusBatch]:
    return {f"t{i}": simulate_batch(n_loci, 20, TRUE, seed=i) for i in range(2)}


def _empty() -> LocusBatch:
    batch = simulate_batch(1, 5, TRUE)
    return LocusBatch(batch.log_bf[:0], batch.a[:0], batch.offsets[:1], batch.names)


@pytest.fixture(scope="module")
def small_fit():
    return fit_panel(_batches(), {"t0": "EAS", "t1": "EUR"}, n_boot=20)


def test_batch_uses_only_estimation_chromosomes_and_skips_controls(panel_inputs):      # spec test 18
    # 합성 GWAS: chr1에 locus 3개(그중 하나가 양성 대조 window와 겹침), chr2에 2개, chr8에 1개
    tb = build_trait_batch(**panel_inputs, exclude_windows=[("chr1", 900_000, 1_100_000)])
    assert set(tb.loci["chrom"]) == {"chr1"} and tb.loci.height == 2 and tb.batch.n_loci == 2
    assert not any(s < 1_100_000 and e > 900_000 for s, e in zip(tb.loci["start"], tb.loci["end"]))
    assert tb.batch.names == LOCAL


def test_batch_holds_every_variant_of_each_window_in_the_order_of_the_loci(panel_inputs):
    tb = build_trait_batch(**panel_inputs, exclude_windows=[CONTROL])
    sizes = np.diff(tb.batch.offsets)
    assert tb.loci.columns == ["locus_id", "chrom", "start", "end"]
    # Rank order: the locus of the lead with |z| 8.5 comes before the one with 7.5.
    assert tb.loci["locus_id"].to_list() == ["chr1_2500000", "chr1_3600000"]
    assert (sizes >= 400).all() and sizes.sum() == len(tb.batch.log_bf) == len(tb.batch.a)
    assert set(np.unique(tb.batch.a[:, 1:])) <= {0.0, 1.0} and tb.batch.a[:, 0].max() > 0


def test_controls_are_half_open(panel_inputs):
    everything = build_trait_batch(**panel_inputs, exclude_windows=[])
    start, end = everything.loci.filter(locus_id="chr1_1000000").select("start", "end").row(0)
    touching = [("chr1", 0, start), ("chr2", start, end)]
    assert build_trait_batch(**panel_inputs, exclude_windows=touching).batch.n_loci == 3
    overlapping = [("chr1", 0, start + 1)]
    assert build_trait_batch(**panel_inputs, exclude_windows=overlapping).batch.n_loci == 2


def test_holdout_chromosomes_enter_neither_batch(panel_inputs):
    for chroms, expected in ((EST_CHROMS, {"chr1"}), (VAL_CHROMS, {"chr2"})):
        tb = build_trait_batch(**panel_inputs, exclude_windows=[], chroms=chroms)
        assert set(tb.loci["chrom"]) == expected
    for chrom in ("chr8", "chr22"):
        with pytest.raises(ValueError, match=chrom):
            build_trait_batch(**panel_inputs, exclude_windows=[], chroms=("chr1", chrom))


def test_column_names_of_the_file(panel_inputs):
    path = panel_inputs["sumstats"]
    # Rewritten in place, so polars gets the bytes: Windows cannot write a file it has mapped.
    table = pl.read_csv(path.read_bytes(), separator="\t")
    table.rename({"beta": "effect"}).write_csv(path, separator="\t")
    tb = build_trait_batch(**panel_inputs, exclude_windows=[CONTROL], columns={"beta": "effect"})
    assert tb.batch.n_loci == 2


@pytest.mark.parametrize(("n_strong", "used"), [(300, 0), (299, 1)])
def test_locus_limit_is_taken_before_the_chromosome_filter(monkeypatch, panel_inputs, n_strong, used):
    """The 301st locus stays out although chr2's loci are filtered away afterwards."""
    strong = [variant_at("chr2", 10_000 + i * 1_100_000).with_columns(z=pl.lit(10.0))
              for i in range(n_strong)]
    weak = variant_at("chr1", 10_000).with_columns(z=pl.lit(6.0))
    table = pl.concat([weak, *strong])
    def stub(*_: object) -> tuple[pl.DataFrame, dict[str, int]]:
        return table, {}

    monkeypatch.setattr(fit_module, "harmonize", stub)
    tb = build_trait_batch(**panel_inputs, exclude_windows=[])
    assert tb.batch.n_loci == tb.loci.height == used


def test_locus_settings_come_from_the_config_model(monkeypatch, panel_inputs):
    monkeypatch.setattr(fit_module, "LociConfig", functools.partial(LociConfig, max_loci=1))
    # The strongest lead is on chr22, so no locus is left on the estimation chromosomes.
    assert build_trait_batch(**panel_inputs, exclude_windows=[]).batch.n_loci == 0


def test_panel_code_never_imports_m2():                                               # spec test 19의 앞 절반
    code = "import sys, epispectra.panel.fit, epispectra.panel.report; print(any(m.startswith('epispectra.m2') for m in sys.modules))"
    assert subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.strip() == "False"


@pytest.mark.slow
def test_fit_panel_recovers_weights():
    true = {"ctx_active": 1.0, "e2g_linked": 0.4, "coding_splice": 2.0}
    batches = {f"t{i}": simulate_batch(600, 50, true, seed=i) for i in range(3)}
    pf = fit_panel(batches, {f"t{i}": "EAS" for i in range(3)}, n_boot=100)
    se = pf.boot.std(axis=0, ddof=1)
    for k, name in enumerate(LOCAL):
        assert abs(pf.theta.values[name] - true[name]) <= 4 * se[k] + 0.05
        lo, hi = pf.theta.intervals[name]; assert lo < pf.theta.values[name] < hi
    assert all(pf.theta.values[n] == PRESPECIFIED[n] for n in LOOKUP)
    assert pf.theta.source == {"local": "panel", "lookup": "prespecified"} and set(pf.leave_one_out) == set(batches)


def test_fit_values_intervals_and_subsets(small_fit):
    assert small_fit.boot.shape == (20, 3) and small_fit.n_boot_failed == 0
    low = np.quantile(small_fit.boot, 0.025, axis=0)
    assert [small_fit.theta.intervals[n][0] for n in LOCAL] == pytest.approx(low.tolist())
    assert set(small_fit.theta.intervals) == set(LOCAL)
    assert all(small_fit.theta.values[n] == PRESPECIFIED[n] for n in LOOKUP)
    assert set(small_fit.per_trait) == set(small_fit.leave_one_out) == {"t0", "t1"}
    assert set(small_fit.per_ancestry) == {"EAS", "EUR"}
    # With two traits, leaving one out is the fit of the other one.
    assert small_fit.leave_one_out["t0"] == small_fit.per_trait["t1"] == small_fit.per_ancestry["EUR"]
    assert small_fit.n_loci == {"t0": 40, "t1": 40} and small_fit.notes == ()


def test_fit_is_determined_by_the_seed(small_fit):
    ancestry = {"t0": "EAS", "t1": "EUR"}
    batches = _batches()
    again = fit_panel({k: batches[k] for k in ("t1", "t0")}, ancestry, n_boot=20)
    assert np.array_equal(again.boot, small_fit.boot) and again.theta == small_fit.theta
    other = fit_panel(batches, ancestry, n_boot=20, seed=1)
    assert not np.array_equal(other.boot, small_fit.boot)


def test_too_small_subsets_are_nan_with_a_note():
    batches = {"t0": simulate_batch(40, 20, TRUE), "t1": _empty()}
    pf = fit_panel(batches, {"t0": "EAS", "t1": "EUR"}, n_boot=5)
    for values in (pf.per_trait["t1"], pf.leave_one_out["t0"], pf.per_ancestry["EUR"]):
        assert all(math.isnan(v) for v in values.values())
    assert math.isfinite(pf.per_trait["t0"]["ctx_active"]) and len(pf.notes) == 3
    assert pf.n_loci == {"t0": 40, "t1": 0}


def test_a_panel_without_any_locus_is_an_error():
    with pytest.raises(ValueError, match="no locus"):
        fit_panel({"t0": _empty()}, {"t0": "EAS"})


@pytest.mark.parametrize("n_failing", [2, 3])
def test_failed_replicates_are_counted_up_to_five_percent(monkeypatch, n_failing):
    real, calls = fit_module.bootstrap_theta, []

    def sometimes(*args, **kwargs):
        calls.append(kwargs["seed"])
        if len(calls) == 1:
            return np.full((1, 3), np.nan)
        if len(calls) <= n_failing:
            raise FloatingPointError("no")
        return real(*args, **kwargs)

    monkeypatch.setattr(fit_module, "bootstrap_theta", sometimes)
    batches = {"t0": simulate_batch(10, 5, TRUE)}
    if n_failing > 2:  # 3 of 40 is more than 5%
        with pytest.raises(RuntimeError, match="3 of 40"):
            fit_panel(batches, {"t0": "EAS"}, n_boot=40)
    else:
        pf = fit_panel(batches, {"t0": "EAS"}, n_boot=40)
        assert pf.n_boot_failed == 2 and len(pf.boot) == 38 and len(set(calls)) == 40


def test_validation_table_compares_local_weights_with_uniform(small_fit):
    batch = simulate_batch(30, 20, TRUE, seed=5)
    table = validation_table({"b": batch, "a": _empty()}, small_fit.theta)
    assert table.columns == ["trait_id", "n_loci", "mean_log_marginal_local",
                             "mean_log_marginal_uniform", "diff"]
    empty, row = table.rows(named=True)
    assert empty["trait_id"] == "a" and empty["n_loci"] == 0 and math.isnan(empty["diff"])
    local = mean_log_marginal(small_fit.theta.vector(LOCAL), batch)
    assert row["mean_log_marginal_local"] == local
    assert row["mean_log_marginal_uniform"] == mean_log_marginal(np.zeros(3), batch)
    assert row["diff"] == local - row["mean_log_marginal_uniform"] > 0


def test_outputs_written_and_loadable(tmp_path, small_fit):
    write_panel_outputs(small_fit, TRAITS, VALIDATION, tmp_path)
    t = load_theta_frozen(tmp_path / "theta_frozen.json")
    est = json.loads((tmp_path / "theta_frozen.json").read_text())["estimation"]
    assert t.source["local"] == "panel" and est["chromosomes"] == list(EST_CHROMS) and est["ridge_lambda"] == 1.0
    assert (tmp_path / "panel_report.md").exists() and (tmp_path / "panel_traits.tsv").exists()


def test_output_contents(tmp_path, small_fit, mini):
    write_panel_outputs(small_fit, [*TRAITS, make_trait("unused")], VALIDATION, tmp_path,
                        violations=[], reference_trait="sle")
    data = json.loads((tmp_path / "theta_frozen.json").read_text(encoding="utf-8"))
    estimation = data["estimation"]
    assert estimation["objective"] == small_fit.fit.objective
    assert estimation["n_traits"] == 2 and estimation["n_loci"] == 80
    assert estimation["seed"] == 20270101 and estimation["code_version"] == "2.0.0"
    assert estimation["n_boot"] == 20 and estimation["multiple_optima"] in (True, False)
    odds = math.exp(sum(data["theta"][n] for n in ("ctx_active", "e2g_linked", "ag_impact", "ag_x_ctx")))
    assert data["max_noncoding_prior_odds"] == pytest.approx(odds)

    # The bundle reader takes the file as it is.
    (mini.root / "theta_frozen.json").write_bytes((tmp_path / "theta_frozen.json").read_bytes())
    assert Bundle(mini.root).theta_frozen() == small_fit.theta

    report = (tmp_path / "panel_report.md").read_text(encoding="utf-8")
    for part in ("## Estimates", "## Per trait", "## Leave one trait out", "## Per ancestry",
                 "## Validation", "## Panel conditions", "max_noncoding_prior_odds",
                 "No panel condition is violated.", "| t0 | 5 | 1.5000 | 1.0000 | 0.5000 |",
                 "| t1 | 0 | n/a | n/a | n/a |", "Reference trait, which must not be in the panel: sle."):
        assert part in report, part
    low, high = small_fit.theta.intervals["ctx_active"]
    value = small_fit.theta.values["ctx_active"]
    assert f"| ctx_active | {value:.4f} | {low:.4f} | {high:.4f} |" in report
    assert "\n\n|" in report and "|\n|" in report and "unused" not in report

    assert load_panel_traits(tmp_path / "panel_traits.tsv") == TRAITS
    per_trait = pl.read_csv(tmp_path / "per_trait.tsv", separator="\t")
    assert per_trait.columns == [
        "trait_id", "weight", "estimate", "n_loci", "build", "build_source",
        "rows_read", "rows_kept", *REASONS, "strand_flipped",
    ]
    assert per_trait["rows_read"].null_count() == 6  # no counts were given
    assert per_trait.height == 6 and set(per_trait["build_source"]) == {"traits table"}
    assert per_trait["estimate"][0] == small_fit.per_trait["t0"]["ctx_active"]


def test_largest_odds_with_a_negative_local_weight_is_written(tmp_path, small_fit):
    values = small_fit.theta.values | {"ctx_active": -2.0, "e2g_linked": -0.5}
    # The intervals of the fit stay; the report only prints them.
    fit = dataclasses.replace(small_fit, theta=dataclasses.replace(small_fit.theta, values=values))
    write_panel_outputs(fit, TRAITS, VALIDATION, tmp_path)
    data = json.loads((tmp_path / "theta_frozen.json").read_text(encoding="utf-8"))
    # Only the sequence effect raises the prior: ag_impact, pre-specified log 4.
    assert data["max_noncoding_prior_odds"] == pytest.approx(4.0)
    report = (tmp_path / "panel_report.md").read_text(encoding="utf-8")
    assert "(max_noncoding_prior_odds): 4.0000." in report


def test_report_without_a_check_and_with_missing_estimates(tmp_path):
    batches = {"t0": simulate_batch(40, 20, TRUE), "t1": _empty()}
    pf = fit_panel(batches, {"t0": "EAS", "t1": "EUR"}, n_boot=5)
    write_panel_outputs(pf, TRAITS, VALIDATION, tmp_path / "out")
    report = (tmp_path / "out" / "panel_report.md").read_text(encoding="utf-8")
    assert "were not checked" in report and "## Estimates that could not be made" in report
    assert "| t1 | 0 | n/a | n/a | n/a |" in report


def test_batch_holds_what_harmonisation_counted(panel_inputs):
    path = panel_inputs["sumstats"]
    table = pl.read_csv(path.read_bytes(), separator="\t", infer_schema=False)  # rewritten below
    extra = pl.concat([
        table.head(2).with_columns(chromosome=pl.lit("X")),
        table.head(3).with_columns(effect_allele=pl.lit("<DEL>")),
    ])
    pl.concat([table, extra]).write_csv(path, separator="\t")
    counts = build_trait_batch(**panel_inputs, exclude_windows=[]).counts
    assert counts.rows_read == table.height + 5
    assert counts.dropped["non_autosomal"] == 2 and counts.dropped["unsupported_allele"] == 3
    assert counts.rows_kept == counts.rows_read - sum(counts.dropped.values()) > 0
    assert counts.strand_flipped == 0


def test_counts_are_written_with_zero_for_a_reason_that_dropped_nothing(tmp_path, small_fit):
    counts = {"t0": M0Counts(10, 7, {"ref_mismatch": 3}), "t1": M0Counts(5, 5, {})}
    write_panel_outputs(small_fit, TRAITS, VALIDATION, tmp_path, m0_counts=counts)
    rows = pl.read_csv(tmp_path / "per_trait.tsv", separator="\t").unique("trait_id", maintain_order=True)
    assert rows["rows_read"].to_list() == [10, 5] and rows["rows_kept"].to_list() == [7, 5]
    assert rows["ref_mismatch"].to_list() == [3, 0] and rows["duplicate"].to_list() == [0, 0]
    assert rows["strand_flipped"].to_list() == [0, 0]
    report = (tmp_path / "panel_report.md").read_text(encoding="utf-8")
    assert "## Rows of the files" in report and "| ref_mismatch |" in report
    zeros = ["0"] * len(REASONS)
    zeros[REASONS.index("ref_mismatch")] = "3"
    assert f"| t0 | 10 | 7 | {' | '.join(zeros)} |" in report


def test_the_bootstrap_is_given_the_trait_of_every_locus(monkeypatch):
    real, seen = fit_module.bootstrap_theta, []

    def recorded(*args, **kwargs):
        seen.append(kwargs.get("groups"))
        return real(*args, **kwargs)

    monkeypatch.setattr(fit_module, "bootstrap_theta", recorded)
    batches = {"t0": simulate_batch(12, 10, TRUE, seed=0), "t1": simulate_batch(7, 10, TRUE, seed=1)}
    fit_panel(batches, {"t0": "EAS", "t1": "EUR"}, n_boot=3)
    assert len(seen) == 3
    for groups in seen:
        assert groups is not None and groups.tolist() == [0] * 12 + [1] * 7
