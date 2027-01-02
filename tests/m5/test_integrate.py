# The test bodies from the task brief are kept verbatim and leave parameters unannotated.
# pyright: reportMissingParameterType=false, reportUnknownParameterType=false
# pyright: reportUnknownArgumentType=false, reportUnknownVariableType=false
# pyright: reportOperatorIssue=false
"""Tests of the final posterior, its ledger and flags, and stage ``m5``."""

import dataclasses
import json
import logging
import math
from typing import Any

import numpy as np
import polars as pl
import pytest
from scipy.stats import norm

import epispectra.m5.integrate as m5
from epispectra.config import SequenceConfig, config_hash, load_config
from epispectra.core.posterior import Ledger, credible_set, make_ledger
from epispectra.core.theta import ANNOTATIONS, BOUNDS, LOOKUP, prespecified_theta
from epispectra.m1.finemap import run_bf, run_pass1
from epispectra.m3.context import run as run_m3
from epispectra.m4.links import run as run_m4
from epispectra.m5.integrate import SECTIONS, STAGE, assemble_annotations, inputs, integrate, run
from epispectra.pipeline import RunContext
from epispectra.provenance import sha256_file
from epispectra.schemas import M0_VARIANTS, M2_VARIANT, M5_LOCI, M5_POSTERIOR
from tests.conftest import write_cfg
from tests.m1.conftest import tables_from
from tests.m5.conftest import lookup_table, m5_args


def test_invariants_and_contributions(m5_inputs):                          # spec test 3, A2
    out = integrate(**m5_inputs, theta=prespecified_theta(), mode="fixed", w=0.04).posterior
    resid = out["log_bf"] + sum(out[f"contrib_{n}"] for n in ANNOTATIONS) - out["log_z_locus"] - out["log_alpha"]
    assert resid.abs().max() <= 1e-9
    assert all(abs(s - 1) <= 1e-9 for s in out.group_by("locus_id").agg(pl.col("alpha").sum())["alpha"])
    assert np.allclose(out["contrib_ctx_active"], math.log(3) * out["ctx_active"].to_numpy(), atol=1e-12)
    assert out.columns[: len(M5_POSTERIOR)] == list(M5_POSTERIOR)


def test_uniform_mode_is_renormalized_uniform(m5_inputs):
    # The mode decides, whatever theta is given.
    result = integrate(**m5_inputs, theta=prespecified_theta(), mode="uniform", w=0.04)
    out = result.posterior
    total = out.select(pl.col("alpha_uniform").sum().over("locus_id")).to_series()
    assert np.allclose(out["alpha"], out["alpha_uniform"] / total, rtol=1e-9, atol=0)
    for name in ANNOTATIONS:
        assert (out[f"contrib_{name}"] == 0).all()
    assert out["ctx_active"].max() > 0
    assert set(result.theta_json["theta"].values()) == {0.0} and result.theta_json["mode"] == "uniform"
    assert result.loci["theta_stable"].all()
    assert result.loci["excluded_mass_bound"].equals(result.loci["uniform_mass_outside"], check_names=False)


def test_candidate_posterior_within_bound(m5_inputs_full_and_candidates):  # spec test 8
    full, cand, b = m5_inputs_full_and_candidates        # 같은 locus를 scope all과 candidates로 계산한 alpha, 그리고 excluded_mass_bound
    assert np.all(cand - full <= b / (1 - b) + 1e-12) and np.all(cand >= full - 1e-12)
    assert np.max(cand - full) > 0.01  # the cap makes the difference visible


def test_flags(m5_inputs_with_planted_cases):
    case = m5_inputs_with_planted_cases
    out = integrate(**case.inputs, theta=prespecified_theta(), mode="fixed", w=0.04)
    flags = dict(out.posterior.select("variant_id", "flags").iter_rows())
    assert flags == {
        case.ids["boosted"]: ["close_competitor", "prior_dominated"],
        case.ids["plain"]: ["backend_missing"],
        case.ids["first"]: ["close_competitor"],
        case.ids["second"]: ["direction_ambiguous"],
        case.ids["alone"]: ["backend_missing"],
    }
    # Doubling the weights keeps chr1's top, halving them does not.
    loci = dict(out.loci.select("locus_id", "flags").iter_rows())
    assert loci == {
        "chr1_1000000": ["single_signal_assumed", "theta_sensitive"],
        "chr2_1000000": ["single_signal_assumed"],
        "chr3_1000000": ["single_signal_assumed"],
    }
    low = integrate(**case.low_budget, theta=prespecified_theta(), mode="fixed", w=0.04).loci
    assert low["n_candidates"].to_list() == [1, 1, 1]
    for row in low.iter_rows(named=True):
        assert "coverage_lowered" in row["flags"] and "single_signal_assumed" in row["flags"]
        assert ("coverage_low" in row["flags"]) == (row["excluded_mass_bound"] > 0.05)
        assert ("coverage_low" in row["flags"]) == (row["locus_id"] != "chr3_1000000")


def test_threads_do_not_change_output(m5_inputs):                          # spec test 10
    a = integrate(**m5_inputs, theta=prespecified_theta(), mode="fixed", w=0.04, threads=1)
    b = integrate(**m5_inputs, theta=prespecified_theta(), mode="fixed", w=0.04, threads=10)
    assert a.posterior.equals(b.posterior) and a.loci.equals(b.loci)


def test_none_backend_sets_lookup_to_zero(m5_inputs, m5_tables):
    candidates = m5_inputs["m1_variants"].filter("is_candidate")
    annot = assemble_annotations(candidates, m5_tables.local, None)
    assert annot.columns == ["variant_id", *ANNOTATIONS, "backend_missing"]
    assert annot["variant_id"].equals(candidates["variant_id"])
    assert (annot["ag_impact"] == 0).all() and (annot["ag_x_ctx"] == 0).all()
    args: dict[str, Any] = {**m5_inputs, "annot": annot}
    out = integrate(**args, theta=prespecified_theta(), mode="fixed", w=0.04)
    assert all("backend_missing" in f for f in out.posterior["flags"])


def test_assemble_annotations_from_a_lookup_table():
    ids = ["a", "b", "c", "d"]
    local = pl.DataFrame(
        {"variant_id": ids[::-1], "ctx_active": [1.0, 1.0, 0.5, 0.25], "e2g_linked": [0, 1, 0, 1], "coding_splice": [0, 0, 1, 0]}
    )
    m2 = lookup_table(pl.Series(["c", "a", "b"]), [0.9, 0.4, 0.8]).with_columns(
        backend_missing=pl.col("variant_id") == "c"
    )
    candidates = pl.DataFrame({"locus_id": ["x", "x", "x", "y"], "variant_id": ids})
    annot = assemble_annotations(candidates, local, m2)
    assert annot["ctx_active"].to_list() == [0.25, 0.5, 1.0, 1.0]
    # c says missing and takes the medians of a and b; d has no row and its locus no score.
    assert annot["ag_impact"].to_list() == pytest.approx([0.4, 0.8, 0.6, 0.0])
    assert annot["ag_x_ctx"].to_list() == pytest.approx([0.1, 0.4, 0.25, 0.0])
    assert annot["backend_missing"].to_list() == [False, False, True, True]
    with pytest.raises(ValueError, match="lack 1 variants"):
        assemble_annotations(candidates, local.slice(1), m2)


def test_a_nan_score_is_a_missing_score():
    ids = ["a", "b", "c"]
    local = pl.DataFrame({"variant_id": ids, "ctx_active": [1.0] * 3, "e2g_linked": [0] * 3, "coding_splice": [0] * 3})
    m2 = lookup_table(pl.Series(ids), [0.2, math.nan, 0.6])
    annot = assemble_annotations(pl.DataFrame({"locus_id": ["x"] * 3, "variant_id": ids}), local, m2)
    assert annot["ag_impact"].to_list() == pytest.approx([0.2, 0.4, 0.6])
    assert annot["backend_missing"].to_list() == [False, True, False]


def test_order_rank_and_locus_summary(m5_inputs):
    result = integrate(**m5_inputs, theta=prespecified_theta(), mode="fixed", w=0.04)
    out, loci, window = result.posterior, result.loci, m5_inputs["m1_variants"]
    assert loci.columns == list(M5_LOCI)
    assert loci["locus_id"].equals(m5_inputs["m1_loci"]["locus_id"])
    assert out["locus_id"].unique(maintain_order=True).equals(loci["locus_id"])
    assert out["pip"].equals(out["alpha"], check_names=False)
    for row in loci.iter_rows(named=True):
        here = out.filter(locus_id=row["locus_id"])
        whole = window.filter(locus_id=row["locus_id"])
        assert here["rank"].to_list() == list(range(1, here.height + 1))
        assert here["alpha"].is_sorted(descending=True)
        assert (row["n_variants"], row["n_candidates"]) == (whole.height, here.height)
        assert here["in_cs95"].to_list() == credible_set(here["alpha"].to_numpy()).tolist()
        uniform = whole.filter(credible_set(whole["alpha_uniform"].to_numpy()))["variant_id"].to_list()
        assert set(here.filter("in_cs95_uniform")["variant_id"]) == set(uniform) & set(here["variant_id"])
        assert (row["cs95_size"], row["cs95_size_uniform"]) == (here["in_cs95"].sum(), len(uniform))
        top_uniform = whole.sort("alpha_uniform", descending=True)["variant_id"][0]
        assert (row["top_variant"], row["top_variant_uniform"]) == (here["variant_id"][0], top_uniform)
        assert row["prior_changed_top"] == (here["variant_id"][0] != top_uniform)
        assert row["lead_neg_log10_p"] == pytest.approx(-math.log10(2 * norm.sf(abs(row["lead_z"]))))
        assert ("w_sensitive" in row["flags"]) == (not row["w_stable"])
        assert ("theta_sensitive" in row["flags"]) == (not row["theta_stable"])
        assert row["flags"] == sorted(row["flags"])
    assert loci["prior_changed_top"].n_unique() == 2


def test_credible_level(m5_inputs):
    a, b = (integrate(**m5_inputs, theta=prespecified_theta(), mode="fixed", w=0.04, level=x) for x in (0.95, 0.5))
    assert (b.loci["cs95_size"] < a.loci["cs95_size"]).all()
    assert (b.loci["cs95_size_uniform"] < a.loci["cs95_size_uniform"]).all()


def test_ties_go_to_the_smaller_variant_id():
    # As text "chr1:1000000" comes before "chr1:999000".
    tables = tables_from([("chr1", 999_000, 6.0), ("chr1", 1_000_000, 6.0), ("chr1", 1_001_000, 40.0)], [(0.0, 0, 0)] * 3)
    args = m5_args(tables, SequenceConfig(scope="all", backend="none"), None)
    out = integrate(**args, theta=prespecified_theta(), mode="fixed", w=0.04)
    assert out.posterior["variant_id"].to_list() == ["chr1:1001000:A:C", "chr1:1000000:A:C", "chr1:999000:A:C"]
    assert out.loci["lead_neg_log10_p"][0] > 300  # p itself would underflow
    tables = tables_from([("chr1", 999_000, 6.0), ("chr1", 1_000_000, 6.0)], [(0.0, 0, 0)] * 2)
    args = m5_args(tables, SequenceConfig(backend="none"), None)
    row = integrate(**args, theta=prespecified_theta(), mode="fixed", w=0.04, level=0.5).loci.row(0, named=True)
    assert row["top_variant"] == row["top_variant_uniform"] == "chr1:1000000:A:C"


def test_w_sensitive_locus():
    tables = tables_from([("chr1", 1_000_000, 6.0), ("chr1", 1_001_000, 6.4)], [(0.0, 0, 0)] * 2)
    v = pl.Series("v", [1e-4, 4e-3])
    tables = dataclasses.replace(tables, m0=tables.m0.with_columns(v))
    args = m5_args(tables, SequenceConfig(), None)
    row = integrate(**args, theta=prespecified_theta(), mode="fixed", w=0.04).loci.row(0, named=True)
    assert row["w_stable"] is False and row["flags"] == ["single_signal_assumed", "w_sensitive"]


def test_a_locus_with_one_variant():
    args = m5_args(tables_from([("chr1", 1_000_000, 6.0)], [(1.0, 0, 0)]), SequenceConfig(), None)
    out = integrate(**args, theta=prespecified_theta(), mode="fixed", w=0.04)
    row = out.loci.row(0, named=True)
    assert out.posterior["alpha"].to_list() == [1.0] and out.posterior["in_cs95"].to_list() == [True]
    assert row["w_stable"] and row["theta_stable"] and not row["prior_changed_top"]
    assert (row["excluded_mass_bound"], row["uniform_mass_outside"]) == (0.0, 0.0)


def test_uniform_mode_bounds_the_uniform_mass():
    # The annotated variant is the only candidate; most of the prior-free mass it lacks
    # is on the other one, which pass 1 makes unlikely.
    tables = tables_from([("chr1", 1_000_000, 6.0), ("chr1", 1_001_000, 5.9)], [(1.0, 1, 1), (0.0, 0, 0)])
    args = m5_args(tables, SequenceConfig(max_candidates_per_locus=1), None)
    pass1_out = 1 - args["m1_variants"].filter("is_candidate")["alpha_pass1"].sum()
    assert pass1_out < 0.05
    row = integrate(**args, theta=prespecified_theta(), mode="uniform", w=0.04).loci.row(0, named=True)
    uniform_out = 1 - args["m1_variants"].filter("is_candidate")["alpha_uniform"].sum()
    assert row["excluded_mass_bound"] == pytest.approx(uniform_out) and uniform_out > 0.3
    assert row["uniform_mass_outside"] == row["excluded_mass_bound"]
    assert "coverage_low" in row["flags"]


# --- checks ----------------------------------------------------------------------


def test_eb_mode_needs_the_local_annotations(m5_inputs):
    with pytest.raises(ValueError, match="local annotations"):
        integrate(**m5_inputs, theta=prespecified_theta(), mode="eb", w=0.04)


def test_a_broken_ledger_is_an_error(m5_inputs, monkeypatch):
    def broken(log_bf, a, theta) -> Ledger:
        ledger = make_ledger(log_bf, a, theta)
        return dataclasses.replace(ledger, log_z=ledger.log_z + 1e-6)

    monkeypatch.setattr(m5, "make_ledger", broken)
    first = m5_inputs["m1_loci"]["locus_id"][0]
    with pytest.raises(RuntimeError, match=rf"{first}.*1\.0+e-06|{first}.*9\.9+e-07"):
        integrate(**m5_inputs, theta=prespecified_theta(), mode="fixed", w=0.04)


@pytest.mark.parametrize("bad", [1e-6, math.nan])
def test_an_alpha_sum_off_one_is_an_error(m5_inputs, monkeypatch, bad):
    def broken(log_bf, a, theta) -> Ledger:
        ledger = make_ledger(log_bf, a, theta)
        return dataclasses.replace(ledger, log_z=ledger.log_z - bad, log_alpha=ledger.log_alpha + bad)

    monkeypatch.setattr(m5, "make_ledger", broken)
    with pytest.raises(RuntimeError, match="chr"):
        integrate(**m5_inputs, theta=prespecified_theta(), mode="fixed", w=0.04)


def test_the_error_names_ten_loci_at_most(monkeypatch):
    def broken(log_bf, a, theta) -> Ledger:
        return dataclasses.replace(make_ledger(log_bf, a, theta), log_z=99.0)

    monkeypatch.setattr(m5, "make_ledger", broken)
    tables = tables_from([(f"chr{i}", 1_000_000, 6.0) for i in range(8, 20)], [(0.0, 0, 0)] * 12)
    with pytest.raises(RuntimeError) as error:
        integrate(**m5_args(tables, SequenceConfig(), None), theta=prespecified_theta(), mode="fixed", w=0.04)
    assert str(error.value).count("_1000000") == 10 and "12 loci" in str(error.value)


def test_missing_rows_are_errors(m5_inputs):
    for name in ("annot", "m0"):
        broken = {**m5_inputs, name: m5_inputs[name].clear()}
        with pytest.raises(ValueError, match="lack"):
            integrate(**broken, theta=prespecified_theta(), mode="fixed", w=0.04)
    with pytest.raises(ValueError, match="m1_loci"):
        integrate(**{**m5_inputs, "m1_loci": m5_inputs["m1_loci"].slice(1)}, theta=prespecified_theta(), mode="fixed", w=0.04)


# --- run ------------------------------------------------------------------------


def _context(tmp_path, mini, m0, **sections):
    sections = {"reference": {"bundle": str(mini.root)}, "sequence": {"backend": "none"}} | sections
    ctx = RunContext(
        cfg=load_config(write_cfg(tmp_path, **sections)),
        run_dir=tmp_path / "run",
        log=logging.getLogger("test_m5"),
    )
    ctx.write("m0_variants.parquet", m0, M0_VARIANTS)
    for stage in (run_bf, run_m3, run_m4, run_pass1):
        stage(ctx)
    return ctx


def _outputs(ctx):
    posterior, loci = (pl.read_parquet(ctx.path(f"m5_{name}.parquet")) for name in ("posterior", "loci"))
    return posterior, loci, json.loads(ctx.path("m5_theta.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("mode", ["fixed", "uniform"])
def test_run_writes_the_outputs_and_the_record(tmp_path, mini, synth_m0, mode):
    ctx = _context(tmp_path, mini, synth_m0, prior={"mode": mode})
    record = run(ctx)
    posterior, loci, theta = _outputs(ctx)

    assert loci.height == 5
    assert posterior.columns == list(M5_POSTERIOR) and loci.columns == list(M5_LOCI)
    assert all("backend_missing" in f for f in posterior["flags"])
    window = pl.read_parquet(ctx.path("m1_variants.parquet"))
    assert posterior.height == window["is_candidate"].sum()
    column = "alpha_pass1" if mode == "fixed" else "alpha_uniform"
    chosen = posterior.join(window.select("variant_id", p=column), on="variant_id", maintain_order="left")
    total = chosen.select(pl.col("p").sum().over("locus_id")).to_series()
    assert np.allclose(chosen["alpha"], chosen["p"] / total, rtol=1e-9, atol=0)

    values = prespecified_theta().values if mode == "fixed" else dict.fromkeys(ANNOTATIONS, 0.0)
    label = "prespecified" if mode == "fixed" else "uniform"
    assert theta == {
        "mode": mode,
        "theta": values | dict.fromkeys(LOOKUP, 0.0),
        "source": {"local": label, "lookup": "uniform"},
        "version": label,
        "intervals": None,
        "constraints": {name: list(BOUNDS[name]) for name in ANNOTATIONS},
        "sensitivity": {
            "n_loci": 5,
            "theta": {"factors": [0.5, 2.0], "n_top_changed": (~loci["theta_stable"]).sum()},
            "w": {"factors": [0.25, 4.0], "n_top_changed": (~loci["w_stable"]).sum()},
        },
        "bundle_version": "2.0.0-mini",
        "w": 0.0225,
        "backend": "none",
    }

    files = inputs(ctx)
    assert files == {
        "m1_variants": ctx.path("m1_variants.parquet"),
        "m1_loci": ctx.path("m1_loci.parquet"),
        "m0_variants": ctx.path("m0_variants.parquet"),
        "m3_context": ctx.path("m3_context.parquet"),
        "m4_variant": ctx.path("m4_variant.parquet"),
        "bundle_manifest": mini.root / "bundle_manifest.json",
    }
    assert STAGE == record.stage == "m5" and record.status == "ok"
    assert SECTIONS == ("input", "finemap", "prior", "sequence")
    assert record.input_hashes == {name: sha256_file(path) for name, path in files.items()}
    assert record.config_hash == config_hash(ctx.cfg, SECTIONS)
    names = ("m5_posterior.parquet", "m5_loci.parquet", "m5_theta.json")
    assert record.outputs == {name: sha256_file(ctx.path(name)) for name in names}
    assert record.rows == {"m5_posterior.parquet": posterior.height, "m5_loci.parquet": 5}
    assert not (ctx.run_dir / "stages").exists()


def test_run_without_lookups_bounds_the_mass_left_by_the_cap(tmp_path, mini, synth_m0):
    # Every variant of a locus has the same signal, so a cap of 5 leaves most of it out.
    flat = synth_m0.with_columns(z=pl.lit(6.0), v=pl.lit(4e-4))
    ctx = _context(tmp_path, mini, flat, sequence={"backend": "none", "max_candidates_per_locus": 5})
    run(ctx)
    _, loci, _ = _outputs(ctx)
    window = pl.read_parquet(ctx.path("m1_variants.parquet")).filter("is_candidate")
    inside = window.group_by("locus_id", maintain_order=True).agg(pl.col("alpha_pass1").sum())
    assert loci["excluded_mass_bound"].to_list() == pytest.approx([1 - s for s in inside["alpha_pass1"]])
    assert loci["excluded_mass_bound"].min() > 0.05
    assert all("coverage_low" in f for f in loci["flags"])


def test_run_without_a_kept_locus(tmp_path, mini, synth_m0):
    ctx = _context(tmp_path, mini, synth_m0.with_columns(z=pl.lit(0.5)))
    record = run(ctx)
    posterior, loci, _ = _outputs(ctx)
    assert record.status == "ok"
    assert record.rows == {"m5_posterior.parquet": 0, "m5_loci.parquet": 0}
    (tmp_path / "full").mkdir()
    other = _context(tmp_path / "full", mini, synth_m0)
    run(other)
    full = _outputs(other)
    assert posterior.schema == full[0].schema and loci.schema == full[1].schema


def test_run_with_a_backend(tmp_path, mini, synth_m0):
    ctx = _context(tmp_path, mini, synth_m0, sequence={"backend": "atlas"})
    assert inputs(ctx)["m2_variant"] == ctx.path("m2_variant.parquet")
    with pytest.raises(FileNotFoundError, match=r"m2_variant\.parquet.*atlas"):
        run(ctx)
    assert not ctx.path("m5_posterior.parquet").exists()

    ids = pl.read_parquet(ctx.path("m1_variants.parquet")).filter("is_candidate")["variant_id"]
    ctx.write("m2_variant.parquet", lookup_table(ids, [0.5] * ids.len()), M2_VARIANT)
    record = run(ctx)
    posterior, loci, theta = _outputs(ctx)
    assert record.input_hashes["m2_variant"] == sha256_file(ctx.path("m2_variant.parquet"))
    assert np.allclose(posterior["contrib_ag_impact"], 0.5 * math.log(4))
    assert theta["theta"] == prespecified_theta().values and theta["backend"] == "atlas"
    assert theta["source"] == {"local": "prespecified", "lookup": "prespecified"}
    assert loci["excluded_mass_bound"].equals(pl.read_parquet(ctx.path("m1_loci.parquet"))["excluded_mass_bound"])


def test_run_in_eb_mode_with_too_few_loci_is_the_fixed_run(tmp_path, mini, synth_m0):
    tables = []
    for mode in ("fixed", "eb"):
        ctx = _context(tmp_path, mini, synth_m0, prior={"mode": mode})
        record = run(ctx)
        tables.append(_outputs(ctx))
    (posterior, loci, theta), (eb_posterior, eb_loci, eb_theta) = tables
    assert eb_posterior.equals(posterior) and eb_loci.equals(loci)
    assert {**theta, "mode": "eb"}.items() <= eb_theta.items()
    assert (eb_theta["used"], eb_theta["reason"]) == ("fixed", "too_few_loci")
    assert len(record.warnings) == 1 and "too_few_loci" in record.warnings[0]


def test_run_ignores_the_number_of_threads_in_the_hash(tmp_path, mini, synth_m0):
    records = []
    for threads in (1, 4):
        ctx = _context(tmp_path, mini, synth_m0, runtime={"threads": threads})
        records.append(run(ctx))
    assert records[0].config_hash == records[1].config_hash
    assert records[0].outputs == records[1].outputs
