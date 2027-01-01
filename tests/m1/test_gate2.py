"""Gate 2: synthetic summary statistics through M0 and ``m1_bf``."""

import logging
from pathlib import Path

import polars as pl

from epispectra.config import load_config
from epispectra.m0.harmonize import run
from epispectra.m0.refseq import RefGenome
from epispectra.m1.finemap import run_bf
from epispectra.pipeline import RunContext
from tests.conftest import write_cfg
from tests.fixtures.genome import make_genome
from tests.fixtures.sumstats import SynthLocus, synth_sumstats


def test_five_synthetic_loci(tmp_path: Path) -> None:
    genome_path = make_genome(tmp_path)
    causal = [
        SynthLocus("chr1", 800_000, 8.0),
        SynthLocus("chr1", 3_000_000, -7.5),
        SynthLocus("chr2", 2_000_000, 9.0),
        SynthLocus("chr8", 2_000_000, -10.0),
        SynthLocus("chr22", 2_000_000, 7.0),
    ]
    cfg = load_config(write_cfg(tmp_path, reference={"genome": str(genome_path)}))
    synth_sumstats(RefGenome(genome_path), causal).write_csv(cfg.input.sumstats, separator="\t")
    ctx = RunContext(cfg=cfg, run_dir=tmp_path / "run", log=logging.getLogger("test_gate2"))

    assert run(ctx).status == "ok"
    assert run_bf(ctx).status == "ok"

    loci = pl.read_parquet(ctx.path("m1_loci_def.parquet"))
    assert loci["status"].to_list() == ["kept"] * 5
    assert sorted(loci["locus_id"]) == sorted(f"{c.chrom}_{c.causal_pos}" for c in causal)
    bf = pl.read_parquet(ctx.path("m1_bf.parquet"))
    sums = bf.group_by("locus_id").agg(pl.col("alpha_uniform").sum())
    assert sums.height == 5
    assert all(abs(s - 1.0) <= 1e-9 for s in sums["alpha_uniform"])
