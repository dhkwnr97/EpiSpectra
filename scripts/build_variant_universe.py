r"""Build the M1 variant universe from user-placed raw data.

Per `docs/implementation_roadmap §2.4 D1.2`, the variant universe targets ~8k-12k
SNVs combining:
- Senescence loci from GSE130306 (Sati 2020).
- Alzheimer's disease lead variants ±500 kb of Bellenguez 2022 fine-mapped CSs.
- Held-out ClinVar non-coding two-star+ variants (for M3 evaluation).

This script reads ClinVar + Bellenguez files the user has placed manually,
applies the documented filters, and writes the canonical `variants` parquet to
`epispectra_data/interim/parquet/variants/universe.parquet`.

Run via:
    uv run python scripts/build_variant_universe.py \\
        --clinvar  epispectra_data/raw/variant/clinvar/2026-05-15/clinvar.vcf.gz \\
        --bellenguez epispectra_data/raw/variant/gwas/ad_bellenguez_2022/GCST90027158.tsv.gz \\
        --out epispectra_data/interim/parquet/variants/universe.parquet \\
        --bellenguez-p-max 1e-5
"""

from __future__ import annotations

from pathlib import Path

import polars as pl
import typer

from epispectra.data.clinvar import load_clinvar_noncoding
from epispectra.data.gwas import load_bellenguez_2022
from epispectra.ingest.parquet_writer import write_parquet_atomic
from epispectra.util.logging import append_run_log, get_logger
from epispectra.util.seeds import SEED, set_global_seed

_LOG = get_logger("build_variant_universe")
app = typer.Typer(no_args_is_help=True)


@app.command()
def build(
    clinvar: Path = typer.Option(..., "--clinvar", help="Path to clinvar.vcf.gz"),
    bellenguez: Path = typer.Option(..., "--bellenguez", help="Path to Bellenguez 2022 sumstats TSV"),
    out: Path = typer.Option(
        Path("epispectra_data/interim/parquet/variants/universe.parquet"),
        "--out",
    ),
    bellenguez_p_max: float = typer.Option(
        1e-5, "--bellenguez-p-max",
        help="Keep GWAS variants with p_value <= this (suggestive significance default).",
    ),
    flanking_kb: int = typer.Option(
        500, "--flanking-kb",
        help="ClinVar variants within this distance of a GWAS lead variant are kept.",
    ),
) -> None:
    r"""Build the variant universe."""
    set_global_seed(SEED)
    _LOG.info("Building variant universe; out=%s", out)

    clinvar_df = load_clinvar_noncoding(clinvar)
    _LOG.info("ClinVar non-coding rows: %d", clinvar_df.height)

    gwas_df = load_bellenguez_2022(bellenguez, p_value_max=bellenguez_p_max)
    _LOG.info("Bellenguez suggestive rows (p<=%.1e): %d", bellenguez_p_max, gwas_df.height)

    # AD universe = GWAS leads + ClinVar variants within ±flanking_kb on the same chromosome.
    flank = flanking_kb * 1000
    gwas_pos = gwas_df.select("chromosome", "position").unique()

    ad_clinvar = clinvar_df.join(
        gwas_pos.rename({"position": "gwas_pos"}),
        on="chromosome",
        how="inner",
    ).filter(
        (pl.col("position") - pl.col("gwas_pos")).abs() <= flank
    ).drop("gwas_pos").unique(subset=["variant_id"])

    _LOG.info("AD-context ClinVar rows (±%dkb of GWAS lead): %d", flanking_kb, ad_clinvar.height)

    # Combine: all GWAS leads + AD-flanked ClinVar (deduped on variant_id).
    # We coerce both to the variant schema (filling nulls for absent fields).
    gwas_as_variants = gwas_df.select(
        "variant_id", "chromosome", "position",
        pl.col("other_allele").alias("ref"),
        pl.col("effect_allele").alias("nominal_alt").alias("alt"),
        pl.lit(None).cast(pl.String).alias("rsid"),
        pl.lit(None).cast(pl.String).alias("clinvar_significance"),
        "source_dataset",
    )

    clinvar_subset = ad_clinvar.select(
        "variant_id", "chromosome", "position", "ref", "alt",
        "rsid", "clinvar_significance", "source_dataset",
    )

    universe = pl.concat([gwas_as_variants, clinvar_subset]).unique(subset=["variant_id"])
    _LOG.info("Variant universe (deduped): %d unique variants", universe.height)

    write_parquet_atomic(universe, out)

    append_run_log({
        "phase": "M1",
        "step": "build_variant_universe",
        "n_clinvar_noncoding": clinvar_df.height,
        "n_bellenguez_suggestive": gwas_df.height,
        "n_ad_flanked_clinvar": ad_clinvar.height,
        "n_universe_total": universe.height,
        "out_path": str(out),
        "params": {"bellenguez_p_max": bellenguez_p_max, "flanking_kb": flanking_kb},
    })
    _LOG.info("Wrote variant universe → %s", out)


if __name__ == "__main__":
    app()
