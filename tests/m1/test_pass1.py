# The test bodies from the task brief are kept verbatim and leave parameters unannotated.
# pyright: reportMissingParameterType=false, reportUnknownParameterType=false
# pyright: reportUnknownArgumentType=false, reportUnknownVariableType=false
# pyright: reportOperatorIssue=false
# ruff: noqa: E702, E741
"""Tests of pass 1: the local-prior posterior, the candidates and stage ``m1_pass1``."""

import dataclasses
import logging
import math

import numpy as np
import polars as pl
import pytest

from epispectra.config import SequenceConfig, config_hash, load_config
from epispectra.core.candidates import excluded_mass_bound
from epispectra.core.theta import LOCAL, prespecified_theta
from epispectra.m1 import finemap
from epispectra.m1.finemap import (
    PASS1_SECTIONS,
    PASS1_STAGE,
    pass1,
    pass1_inputs,
    run_bf,
    run_pass1,
)
from epispectra.m3.context import run as run_m3
from epispectra.m4.links import run as run_m4
from epispectra.pipeline import RunContext
from epispectra.provenance import sha256_file
from epispectra.schemas import M0_VARIANTS, M1_LOCI, M1_VARIANTS
from tests.conftest import write_cfg


def test_pass1_ignores_lookup_weights_and_mode(bf, local, loci):
    t1 = prespecified_theta()
    t2 = dataclasses.replace(t1, values={**t1.values, "ag_impact": 0.0, "ag_x_ctx": 0.0})
    v1, _ = pass1(bf, local, t1, SequenceConfig(), loci); v2, _ = pass1(bf, local, t2, SequenceConfig(), loci)
    assert v1["alpha_pass1"].equals(v2["alpha_pass1"])


def test_uniform_mass_outside_identity(bf, local, loci):                   # spec test 14
    v, l = pass1(bf, local, prespecified_theta(), SequenceConfig(), loci)
    for row in l.iter_rows(named=True):
        g = v.filter(pl.col("locus_id") == row["locus_id"])
        assert abs(g["alpha_uniform"].sum() - 1.0) <= 1e-9
        assert row["uniform_mass_outside"] == pytest.approx(1.0 - g.filter("is_candidate")["alpha_uniform"].sum(), abs=1e-12)
        assert g.filter("is_candidate")["alpha_pass1"].sum() >= row["coverage"] - 1e-12
        assert row["excluded_mass_bound"] == pytest.approx(excluded_mass_bound(1 - g.filter("is_candidate")["alpha_pass1"].sum(), math.log(8)))  # pyright: ignore[reportArgumentType]


def test_budget_and_scope(bf, local, loci):
    v, l = pass1(bf, local, prespecified_theta(), SequenceConfig(max_lookups=200), loci)
    assert v["is_candidate"].sum() <= 200 and l["coverage"].n_unique() == 1 and l["coverage"][0] < 0.999
    assert all("coverage_lowered" in f for f in l["flags"])
    v, l = pass1(bf, local, prespecified_theta(), SequenceConfig(scope="all"), loci)
    assert v["is_candidate"].all() and (l["excluded_mass_bound"] == 0).all() and (l["coverage"] == 1).all()


def test_tables_and_order(bf, local, loci):
    # The local table may come in any order.
    v, l = pass1(bf, local.reverse(), prespecified_theta(), SequenceConfig(), loci)
    assert v.columns == list(M1_VARIANTS) and l.columns == list(M1_LOCI)
    assert v.select("locus_id", "variant_id", "log_bf", "alpha_uniform").equals(
        bf.select("locus_id", "variant_id", "log_bf", "alpha_uniform")
    )
    kept = loci.filter(status="kept")
    assert kept.height == 5 < loci.height and loci["status"][0] != "kept"
    assert l.select("locus_id", "chrom", "start", "end", "lead_variant", "lead_z").equals(
        kept.select("locus_id", "chrom", "start", "end", "lead_variant", "lead_z")
    )
    assert l["n_variants"].to_list() == [300] * 5
    counts = v.group_by("locus_id", maintain_order=True).agg(pl.col("is_candidate").sum())
    assert l["n_candidates"].to_list() == counts["is_candidate"].to_list()
    assert l["flags"].to_list() == [[]] * 5 and l["coverage"].to_list() == [0.999] * 5


def test_the_posterior_uses_the_local_weights(bf, local, loci):
    v, _ = pass1(bf, local, prespecified_theta(), SequenceConfig(), loci)
    joined = v.join(local, on="variant_id", maintain_order="left")
    score = joined.select(LOCAL).to_numpy() @ np.log([3, 1.5, 10])
    weighted = joined.with_columns(weight=pl.Series(np.exp(joined["log_bf"].to_numpy() + score)))
    expected = weighted.select(pl.col("weight") / pl.col("weight").sum().over("locus_id")).to_series()
    assert np.allclose(v["alpha_pass1"], expected, rtol=1e-9, atol=0)


def test_the_bound_uses_the_mass_left_out_by_the_cap(bf, local, loci):
    seq = SequenceConfig(max_candidates_per_locus=5)
    v, l = pass1(bf, local, prespecified_theta(), seq, loci)
    assert l["n_candidates"].to_list() == [5] * 5 and l["coverage"].to_list() == [0.999] * 5
    inside = v.filter("is_candidate").group_by("locus_id", maintain_order=True).agg(pl.col("alpha_pass1").sum())
    expected = [excluded_mass_bound(1 - s, math.log(8)) for s in inside["alpha_pass1"]]
    assert l["excluded_mass_bound"].to_list() == pytest.approx(expected)
    assert min(expected) > 0.05 and l["flags"].to_list() == [["coverage_low"]] * 5


def test_backend_none_changes_the_bound_only(bf, local, loci):
    v1, l1 = pass1(bf, local, prespecified_theta(), SequenceConfig(max_candidates_per_locus=5), loci)
    v2, l2 = pass1(bf, local, prespecified_theta(), SequenceConfig(backend="none", max_candidates_per_locus=5), loci)
    assert v1.equals(v2)
    inside = v2.filter("is_candidate").group_by("locus_id", maintain_order=True).agg(pl.col("alpha_pass1").sum())
    assert l2["excluded_mass_bound"].to_list() == pytest.approx([1 - s for s in inside["alpha_pass1"]])
    assert (l2["excluded_mass_bound"] < l1["excluded_mass_bound"]).all()


@pytest.mark.parametrize("backend", ["atlas", "none"])
def test_a_budget_below_one_per_locus_is_an_error(bf, local, loci, backend):
    with pytest.raises(ValueError, match="at least 5 lookups"):
        pass1(bf, local, prespecified_theta(), SequenceConfig(max_lookups=4, backend=backend), loci)


def test_scope_all_respects_the_lookup_limit(bf, local, loci):
    theta = prespecified_theta()
    with pytest.raises(ValueError, match=r"1500.*1499.*max_lookups.*candidates"):
        pass1(bf, local, theta, SequenceConfig(scope="all", max_lookups=1499), loci)
    assert pass1(bf, local, theta, SequenceConfig(scope="all", max_lookups=1500), loci)[0]["is_candidate"].all()
    v, l = pass1(bf, local, theta, SequenceConfig(scope="all", max_lookups=1, backend="none"), loci)
    assert v["is_candidate"].all() and (l["uniform_mass_outside"] == 0).all()
    assert l["flags"].to_list() == [[]] * 5


def test_a_locus_with_one_variant(bf, local, loci):
    lead = loci.filter(status="kept").head(1)
    one = bf.filter(pl.col("variant_id").is_in(lead["lead_variant"].implode())).with_columns(alpha_uniform=1.0)
    v, l = pass1(one, local, prespecified_theta(), SequenceConfig(), lead)
    assert v["is_candidate"].to_list() == [True] and v["alpha_pass1"].to_list() == [1.0]
    assert (l["excluded_mass_bound"][0], l["uniform_mass_outside"][0]) == (0.0, 0.0)


def test_no_kept_locus(bf, local, loci):
    full = pass1(bf, local, prespecified_theta(), SequenceConfig(), loci)
    for scope in ("candidates", "all"):
        empty = pass1(
            bf.clear(), local.clear(), prespecified_theta(), SequenceConfig(scope=scope), loci.filter(pl.col("status") != "kept")
        )
        assert [t.height for t in empty] == [0, 0]
        assert [t.schema for t in empty] == [t.schema for t in full]


def test_inconsistent_tables_are_errors(bf, local, loci):
    theta, seq = prespecified_theta(), SequenceConfig()
    with pytest.raises(ValueError, match="local annotations lack 1 variants"):
        pass1(bf, local.slice(1), theta, seq, loci)
    with pytest.raises(ValueError, match="kept loci"):
        pass1(bf, local, theta, seq, loci.filter(status="kept").slice(1))
    with pytest.raises(ValueError, match="consecutive"):
        pass1(pl.concat([bf.slice(1), bf.head(1)]), local, theta, seq, loci)


# --- run ------------------------------------------------------------------------


def _context(tmp_path, mini, m0, **sections):
    sections = {"reference": {"bundle": str(mini.root)}} | sections
    ctx = RunContext(
        cfg=load_config(write_cfg(tmp_path, **sections)),
        run_dir=tmp_path / "run",
        log=logging.getLogger("test_pass1"),
    )
    ctx.write("m0_variants.parquet", m0, M0_VARIANTS)
    for stage in (run_bf, run_m3, run_m4):
        stage(ctx)
    return ctx


@pytest.mark.parametrize("mode", ["fixed", "uniform"])
def test_run_writes_the_tables_and_the_record(tmp_path, mini, synth_m0, mode):
    ctx = _context(tmp_path, mini, synth_m0, sequence={"backend": "none"}, prior={"mode": mode})
    record = run_pass1(ctx)

    v, l = (pl.read_parquet(ctx.path(f"{name}.parquet")) for name in ("m1_variants", "m1_loci"))
    local = pl.read_parquet(ctx.path("m3_context.parquet")).join(
        pl.read_parquet(ctx.path("m4_variant.parquet")), on="variant_id"
    )
    # The bundle holds the pre-specified weights; the mode changes nothing.
    expected = pass1(
        pl.read_parquet(ctx.path("m1_bf.parquet")),
        local,
        prespecified_theta(),
        ctx.cfg.sequence,
        pl.read_parquet(ctx.path("m1_loci_def.parquet")),
    )
    assert v.equals(expected[0]) and l.equals(expected[1])
    assert l.height == 5 and not v["alpha_pass1"].equals(v["alpha_uniform"])

    files = pass1_inputs(ctx)
    assert files == {
        "m1_bf": ctx.path("m1_bf.parquet"),
        "m1_loci_def": ctx.path("m1_loci_def.parquet"),
        "m0_variants": ctx.path("m0_variants.parquet"),
        "m3_context": ctx.path("m3_context.parquet"),
        "m4_variant": ctx.path("m4_variant.parquet"),
        "bundle_manifest": mini.root / "bundle_manifest.json",
    }
    assert PASS1_STAGE == record.stage == "m1_pass1" and record.status == "ok"
    assert PASS1_SECTIONS == ("sequence",)
    assert record.input_hashes == {name: sha256_file(path) for name, path in files.items()}
    assert record.config_hash == config_hash(ctx.cfg, PASS1_SECTIONS)
    names = ("m1_variants.parquet", "m1_loci.parquet")
    assert record.outputs == {name: sha256_file(ctx.path(name)) for name in names}
    assert record.rows == {"m1_variants.parquet": v.height, "m1_loci.parquet": 5}
    assert not (ctx.run_dir / "stages").exists()
    assert finemap.STAGE == "m1_bf"


def test_run_without_a_kept_locus(tmp_path, mini, synth_m0):
    ctx = _context(tmp_path, mini, synth_m0.with_columns(z=pl.lit(0.5)))
    record = run_pass1(ctx)
    assert record.status == "ok"
    assert record.rows == {"m1_variants.parquet": 0, "m1_loci.parquet": 0}


def test_run_lets_the_budget_error_through(tmp_path, mini, synth_m0):
    ctx = _context(tmp_path, mini, synth_m0, sequence={"max_lookups": 4})
    with pytest.raises(ValueError, match="max_total is 4"):
        run_pass1(ctx)
    assert not ctx.path("m1_variants.parquet").exists()
