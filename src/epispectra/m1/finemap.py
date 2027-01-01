"""Per-variant Bayes factors and the uniform-prior posterior: stage ``m1_bf``."""

from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import polars as pl

from epispectra.config import FinemapConfig, config_hash
from epispectra.core.abf import TraitType, default_w, log_abf
from epispectra.core.posterior import log_posterior
from epispectra.m1.loci import LOCI_COLUMNS, assign_variants, define_loci
from epispectra.pipeline import RunContext
from epispectra.provenance import StageRecord, make_stage_record, sha256_file
from epispectra.schemas import M0_VARIANTS

STAGE = "m1_bf"
SECTIONS = ("input", "loci", "finemap")
LOCI_OUTPUT = "m1_loci_def.parquet"
BF_OUTPUT = "m1_bf.parquet"
BF_COLUMNS: tuple[str, ...] = ("locus_id", "variant_id", "chrom", "pos", "log_bf", "alpha_uniform")


def resolve_w(cfg: FinemapConfig, trait_type: TraitType) -> float:
    """The prior effect variance W: the configured one, or the default of the trait type."""
    return default_w(trait_type) if cfg.w == "auto" else cfg.w


def compute_bf(assigned: pl.DataFrame, w: float) -> pl.DataFrame:
    """``log_bf`` of each variant and its posterior under a uniform prior within its locus.

    ``assigned`` is the output of ``assign_variants``; its row order is kept.
    """
    log_bf = log_abf(assigned["z"].to_numpy(), assigned["v"].to_numpy(), w)
    alpha = np.zeros(assigned.height)
    loci = assigned.select("locus_id").with_row_index("row").group_by("locus_id").agg("row")
    for group in loci["row"]:
        rows = group.to_numpy()
        log_alpha, _ = log_posterior(log_bf[rows], np.zeros(rows.size))
        alpha[rows] = np.exp(log_alpha)
    return assigned.select("locus_id", "variant_id", "chrom", "pos").with_columns(
        pl.Series("log_bf", log_bf, dtype=pl.Float64),
        pl.Series("alpha_uniform", alpha, dtype=pl.Float64),
    )


def inputs(ctx: RunContext) -> dict[str, Path]:
    """The files that the stage reads."""
    return {"m0_variants": ctx.path("m0_variants.parquet")}


def run_bf(ctx: RunContext) -> StageRecord:
    """Write ``m1_loci_def.parquet`` and ``m1_bf.parquet`` and return the record."""
    if ctx.cfg.finemap.method == "susie_rss":
        raise RuntimeError('finemap.method "susie_rss" needs the susie extra')
    started = datetime.now(UTC)
    input_hashes = {name: sha256_file(path) for name, path in inputs(ctx).items()}
    variants = ctx.read("m0_variants.parquet", M0_VARIANTS)
    loci = define_loci(variants, ctx.cfg.loci)
    w = resolve_w(ctx.cfg.finemap, ctx.cfg.input.trait_type)
    bf = compute_bf(assign_variants(variants, loci), w)
    ctx.write(LOCI_OUTPUT, loci, LOCI_COLUMNS)
    ctx.write(BF_OUTPUT, bf, BF_COLUMNS)
    warnings: list[str] = []
    if "kept" not in loci["status"].to_list():
        warnings.append("no locus at the configured threshold")
        ctx.log.info(warnings[0])
    return make_stage_record(
        STAGE,
        ctx.run_dir,
        input_hashes=input_hashes,
        config_hash=config_hash(ctx.cfg, SECTIONS),
        outputs=[LOCI_OUTPUT, BF_OUTPUT],
        rows={LOCI_OUTPUT: loci.height, BF_OUTPUT: bf.height},
        warnings=warnings,
        started=started,
    )
