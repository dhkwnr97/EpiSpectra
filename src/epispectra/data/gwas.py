r"""GWAS Catalog summary-statistics parser.

For the AD case study we ingest GWAS sumstats per
`docs/v2_03 §2.1, §9.2`. The user downloads the harmonized sumstats TSV
manually and places it under `epispectra_data/raw/variant/gwas/<gwas_study_id>/<gwas_study_id>.tsv.gz`.

Output rows conform to the `gwas_sumstats` schema in `docs/v2_03 §11.1`.
"""

from __future__ import annotations

from pathlib import Path

import polars as pl

from epispectra.data.sources import Source
from epispectra.util.logging import get_logger

_LOG = get_logger(__name__)

_CANONICAL_CHROMOSOMES: tuple[str, ...] = tuple(f"chr{i}" for i in range(1, 23)) + (
    "chrX",
    "chrY",
)

# GWAS sumstats columns; verify per-file with `head -1`.
# Example: https://www.ebi.ac.uk/gwas/publications/37156999
_GWAS_COLUMN_MAP: dict[str, str] = {
    "chromosome": "chromosome",
    "base_pair_location": "position",
    "other_allele": "other_allele",
    "effect_allele": "effect_allele",
    "beta": "beta",
    "standard_error": "se",
    "p_value": "p_value",
    "effect_allele_frequency": "eaf",
}

_GWAS_SCHEMA_BY_OUTPUT: dict[str, pl.DataType] = {
    "chromosome": pl.String(),
    "position": pl.Int64(),
    "other_allele": pl.String(),
    "effect_allele": pl.String(),
    "beta": pl.Float64(),
    "se": pl.Float64(),
    "p_value": pl.Float64(),
    "eaf": pl.Float32(),
}


def load_gwas_sumstats(
    tsv_gz_path: Path,
    target_chroms: tuple[str, ...] | None = None,
    column_map: dict[str, str] | None = None,
    p_value_max: float | None = None,
) -> pl.DataFrame:
    """Load GWAS sumstats → `gwas_sumstats` schema.

    Parameters
    ----------
    tsv_gz_path:
        Path to `<gwas_study_id>.tsv.gz`.
    target_chroms:
        Optional whitelist of chromosomes (e.g. exclude chr8 + chr22 for
        training-time use to keep holdout discipline; or keep them only for
        the held-out evaluation per `docs/v2_04 §3.2`).
    column_map:
        Override the default column mapping (some GWAS Catalog harmonizations
        ship slightly different column names). Default is `_GWAS_COLUMN_MAP`.
    p_value_max:
        Optional filter — drop variants with `p_value > p_value_max`. Useful for
        sub-genome-wide fine-mapping where the user only wants suggestive hits.

    Returns
    -------
    pl.DataFrame
        Columns: `study_id`, `variant_id`, `chromosome`, `position`,
        `effect_allele`, `other_allele`, `beta`, `se`, `p_value`, `eaf`, `n`.

    Notes
    -----
    Variant ID is built as `chr{chrom}_{pos}_{other_allele}_{effect_allele}`,
    using the GWAS Catalog convention of `other_allele = REF`,
    `effect_allele = ALT`. Multi-allelic sites are kept as separate rows.

    For genome build: the GWAS Catalog harmonized sumstats are already on
    GRCh38. We do NOT call `liftover_hg19_to_hg38` here. If the user supplies
    a hg19-coordinate sumstats file (e.g. raw GWAS submission), liftover must
    be done by the user before calling this function.
    """
    if not tsv_gz_path.exists():
        raise FileNotFoundError(f"GWAS sumstats not found: {tsv_gz_path}")

    mapping = column_map if column_map is not None else _GWAS_COLUMN_MAP
    schema_overrides = {
        source: _GWAS_SCHEMA_BY_OUTPUT[target]
        for source, target in mapping.items()
        if target in _GWAS_SCHEMA_BY_OUTPUT
    }

    _LOG.info("Loading GWAS sumstats: %s", tsv_gz_path)
    df = pl.read_csv(
        tsv_gz_path,
        separator="\t",
        has_header=True,
        null_values=["NA", "."],
        infer_schema_length=10000,
        schema_overrides=schema_overrides,
    )
    missing = [c for c in mapping if c not in df.columns]
    if missing:
        raise KeyError(
            f"GWAS sumstats missing expected columns {missing!r}. "
            f"Found columns: {df.columns}. Pass an explicit `column_map` to remap."
        )
    df = df.rename(mapping).select(list(mapping.values()))

    df = df.with_columns(
        # GWAS Catalog chromosomes are "1".."22"/"X"/"Y"; we standardize to "chrN".
        pl.when(pl.col("chromosome").cast(pl.String).str.starts_with("chr"))
        .then(pl.col("chromosome").cast(pl.String))
        .otherwise(pl.lit("chr") + pl.col("chromosome").cast(pl.String))
        .alias("chromosome"),
    )
    before_chrom_filter = df.height
    df = df.filter(pl.col("chromosome").is_in(_CANONICAL_CHROMOSOMES))
    dropped_contigs = before_chrom_filter - df.height
    if dropped_contigs:
        _LOG.info(
            "GWAS sumstats: dropped %d rows on non-canonical contigs (alt/decoy)",
            dropped_contigs,
        )

    if target_chroms is not None:
        df = df.filter(pl.col("chromosome").is_in(target_chroms))

    if p_value_max is not None:
        df = df.filter(pl.col("p_value") <= p_value_max)

    df = df.with_columns(
        (
            pl.col("chromosome")
            + pl.lit("_")
            + pl.col("position").cast(pl.String)
            + pl.lit("_")
            + pl.col("other_allele")
            + pl.lit("_")
            + pl.col("effect_allele")
        ).alias("variant_id"),
        pl.lit(tsv_gz_path.parent.name).alias("study_id"),
        pl.lit("gwas_sumstats").alias("source_dataset"),
    ).select(
        "study_id",
        "variant_id",
        "chromosome",
        "position",
        "effect_allele",
        "other_allele",
        "beta",
        "se",
        "p_value",
        "eaf",
        "source_dataset",
    )

    _LOG.info("GWAS sumstats: %d sumstats rows after filters", df.height)
    return df
