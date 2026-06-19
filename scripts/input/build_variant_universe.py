r"""Build the M1 variant universe from user-placed raw data.

Per `docs/implementation_roadmap §2.4 D1.2`, the variant universe targets ~8k-12k
SNVs combining:
- GWAS lead variants ±500 kb of GWAS sumstats.
- Held-out ClinVar non-coding two-star+ variants (for M3 evaluation).

This script reads ClinVar + GWAS sumstats files the user has placed manually,
applies the documented filters, and writes the canonical `variants` parquet to
`epispectra_data/interim/parquet/variants/universe.parquet`.

Run via:
    uv run python scripts/build_variant_universe.py \\
        --clinvar  epispectra_data/raw/variant/clinvar/2026-05-15/clinvar.vcf.gz \\
        --gwas-sumstats epispectra_data/raw/variant/gwas/<gwas_study_id>/<gwas_study_id>.tsv.gz \\
        --out epispectra_data/interim/parquet/variants/universe.parquet \\
        --gwas-p-max 1e-5
"""

from __future__ import annotations

from pathlib import Path

import polars as pl
import typer

from epispectra.data.clinvar import load_clinvar_noncoding
from epispectra.data.gwas import load_gwas_sumstats
from epispectra.ingest.parquet_writer import write_parquet_atomic
from epispectra.util.logging import append_run_log, get_logger
from epispectra.util.seeds import SEED, set_global_seed

_LOG = get_logger("build_variant_universe")
app = typer.Typer(no_args_is_help=True)


@app.command()
def build(
    clinvar: Path = typer.Option(..., "--clinvar", help="Path to clinvar.vcf.gz"),
    gwas_sumstats: Path = typer.Option(
        ..., "--gwas-sumstats", help="Path to GWAS sumstats TSV"
    ),
    out: Path = typer.Option(
        Path("epispectra_data/interim/parquet/variants/universe.parquet"),
        "--out",
    ),
    gwas_p_max: float = typer.Option(
        1e-5,
        "--gwas-p-max",
        help="Keep GWAS variants with p_value <= this (suggestive significance default).",
    ),
    flanking_kb: int = typer.Option(
        500,
        "--flanking-kb",
        help="ClinVar variants within this distance of a GWAS lead variant are kept.",
    ),
) -> None:
    r"""Build the variant universe."""
    set_global_seed(SEED)
    _LOG.info("Building variant universe; out=%s", out)

    clinvar_df = load_clinvar_noncoding(clinvar)
    _LOG.info("ClinVar non-coding rows: %d", clinvar_df.height)

    gwas_df = load_gwas_sumstats(gwas_sumstats, p_value_max=gwas_p_max)
    _LOG.info("GWAS suggestive rows (p<=%.1e): %d", gwas_p_max, gwas_df.height)


    # Variant universe = GWAS leads + ClinVar variants within ±flanking_kb on the same chromosome.
    flank = flanking_kb * 1000
    gwas_pos = gwas_df.select("chromosome", "position").unique()

    clinvar_within_flanking_kb = (
        clinvar_df.join(
            gwas_pos.rename({"position": "gwas_pos"}),
            on="chromosome",
            how="inner",
        )
        .filter((pl.col("position") - pl.col("gwas_pos")).abs() <= flank)
        .drop("gwas_pos")
        .unique(subset=["variant_id"])
    )

    _LOG.info("ClinVar rows (±%dkb of GWAS lead): %d", flanking_kb, clinvar_within_flanking_kb.height)

    # Combine: all GWAS leads + ClinVar within flanking_kb (deduped on variant_id).
    # We coerce both to the variant schema (filling nulls for absent fields).
    gwas_as_variants = gwas_df.select(
        "variant_id",
        "chromosome",
        "position",
        pl.col("other_allele").alias("ref"),
        pl.col("effect_allele").alias("nominal_alt").alias("alt"),
        pl.lit(None).cast(pl.String).alias("rsid"),
        pl.lit(None).cast(pl.String).alias("clinvar_significance"),
        "source_dataset",
    )

    clinvar_subset = clinvar_within_flanking_kb.select(
        "variant_id",
        "chromosome",
        "position",
        "ref",
        "alt",
        "rsid",
        "clinvar_significance",
        "source_dataset",
    )

    universe = pl.concat([gwas_as_variants, clinvar_subset]).unique(subset=["variant_id"])
    _LOG.info("Variant universe (deduped): %d unique variants", universe.height)

    write_parquet_atomic(universe, out)

    append_run_log(
        {
            "phase": "M1",
            "step": "build_variant_universe",
            "n_clinvar_noncoding": clinvar_df.height,
            "n_gwas_suggestive": gwas_df.height,
            "n_clinvar_within_flanking_kb": clinvar_within_flanking_kb.height,
            "n_universe_total": universe.height,
            "out_path": str(out),
            "params": {"gwas_p_max": gwas_p_max, "flanking_kb": flanking_kb},
        }
    )
    _LOG.info("Wrote variant universe → %s", out)


if __name__ == "__main__":
    app()
