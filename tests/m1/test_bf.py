# The test bodies from the task brief are kept verbatim.
"""Tests of the Bayes factors, the uniform posterior and the ``m1_bf`` stage."""

import logging
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest

from epispectra.config import FinemapConfig, LociConfig, config_hash, load_config
from epispectra.core.abf import log_abf
from epispectra.m1.finemap import SECTIONS, STAGE, compute_bf, inputs, resolve_w, run_bf
from epispectra.m1.loci import assign_variants, define_loci
from epispectra.pipeline import RunContext
from epispectra.provenance import sha256_file
from epispectra.schemas import M0_VARIANTS
from tests.conftest import write_cfg
from tests.m1.conftest import variant_frame

variants = variant_frame([
    ("chr1", 900_000, 1.0),
    ("chr1", 1_000_000, 9.0),
    ("chr1", 1_100_000, -4.0),
    ("chr2", 2_000_000, -40.0),  # a Bayes factor beyond the float range
    ("chr2", 2_000_500, 0.5),
])

BF_COLUMNS = ["locus_id", "variant_id", "chrom", "pos", "log_bf", "alpha_uniform"]
LOCI_COLUMNS = [
    "locus_id", "chrom", "start", "end", "lead_variant", "lead_pos", "lead_z", "status", "rank",
]


def test_bf_and_uniform_posterior():                    # spec test 14의 앞 절반
    a = assign_variants(variants, define_loci(variants, LociConfig()))
    out = compute_bf(a, 0.04)
    assert np.allclose(out["log_bf"], log_abf(a["z"].to_numpy(), a["v"].to_numpy(), 0.04), rtol=0, atol=1e-12)
    assert all(abs(s - 1.0) <= 1e-9 for s in out.group_by("locus_id").agg(pl.col("alpha_uniform").sum())["alpha_uniform"])


def test_resolve_w():
    assert resolve_w(FinemapConfig(), "case_control") == 0.04 and resolve_w(FinemapConfig(), "quantitative") == 0.0225
    assert resolve_w(FinemapConfig(w=0.01), "case_control") == 0.01


def _context(tmp_path: Path, table: pl.DataFrame, **sections: dict[str, Any]) -> RunContext:
    cfg = load_config(write_cfg(tmp_path, **sections))
    ctx = RunContext(cfg=cfg, run_dir=tmp_path / "run", log=logging.getLogger("test_m1"))
    ctx.write("m0_variants.parquet", table, M0_VARIANTS)
    return ctx


def test_run_bf_writes_both_tables_and_returns_the_record(tmp_path: Path) -> None:
    ctx = _context(tmp_path, variants)
    rec = run_bf(ctx)

    assert STAGE == "m1_bf" and SECTIONS == ("input", "loci", "finemap")
    assert inputs(ctx) == {"m0_variants": ctx.path("m0_variants.parquet")}
    assert (rec.stage, rec.status, rec.warnings) == ("m1_bf", "ok", [])
    assert rec.input_hashes == {"m0_variants": sha256_file(ctx.path("m0_variants.parquet"))}
    assert rec.config_hash == config_hash(ctx.cfg, SECTIONS)
    names = ("m1_loci_def.parquet", "m1_bf.parquet")
    assert rec.outputs == {name: sha256_file(ctx.path(name)) for name in names}
    assert rec.rows == {"m1_loci_def.parquet": 2, "m1_bf.parquet": 5}
    assert not (ctx.run_dir / "stages").exists()  # the pipeline writes the record

    loci = pl.read_parquet(ctx.path("m1_loci_def.parquet"))
    bf = pl.read_parquet(ctx.path("m1_bf.parquet"))
    assert loci.columns == LOCI_COLUMNS and bf.columns == BF_COLUMNS
    assert bf["locus_id"].to_list() == ["chr2_2000000"] * 2 + ["chr1_1000000"] * 3
    assert bf["pos"].to_list() == [2_000_000, 2_000_500, 900_000, 1_000_000, 1_100_000]
    # The trait of this config is quantitative, so W is 0.0225.
    z = np.array([-40.0, 0.5, 1.0, 9.0, -4.0])
    assert np.allclose(bf["log_bf"], log_abf(z, np.full(5, 0.02**2), 0.0225), rtol=0, atol=1e-12)
    assert bf["alpha_uniform"].is_finite().all()


@pytest.mark.parametrize(
    "table",
    [
        variant_frame([("chr1", 1_000_000, 3.0)]),
        variant_frame([("chr6", 30_000_000, 12.0)]),  # the only locus is in the MHC
        variant_frame([]),
    ],
    ids=["not_significant", "mhc_only", "no_variant"],
)
def test_run_bf_without_a_kept_locus(tmp_path: Path, table: pl.DataFrame) -> None:
    ctx = _context(tmp_path, table)
    rec = run_bf(ctx)
    assert rec.status == "ok" and rec.warnings == ["no locus at the configured threshold"]
    loci = pl.read_parquet(ctx.path("m1_loci_def.parquet"))
    bf = pl.read_parquet(ctx.path("m1_bf.parquet"))
    assert loci.columns == LOCI_COLUMNS and bf.columns == BF_COLUMNS and bf.height == 0
    assert bf.schema["log_bf"] == pl.Float64 and bf.schema["pos"] == pl.Int64


def test_susie_rss_needs_the_extra(tmp_path: Path) -> None:
    ctx = _context(tmp_path, variants, finemap={"method": "susie_rss"})
    with pytest.raises(RuntimeError, match="susie"):
        run_bf(ctx)
    assert not ctx.path("m1_bf.parquet").exists()
