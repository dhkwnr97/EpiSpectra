"""GoDMC blood mQTL parser (T1 fallback when ROSMAP T3 is unavailable).

Per `docs/v2_03 §5.4` and `docs/implementation_roadmap §2.4 D1.3`, GoDMC
provides genome-wide mQTL summary statistics in whole blood. We ingest them
into the canonical `methylation_mqtl` schema; downstream code records the
**tissue mismatch** (blood vs. brain) in every manifest entry derived from
this source.

The user places `godmc.tsv.gz` (or per-chromosome TSVs) under
`epispectra_data/raw/methylation/godmc/`.
"""

from __future__ import annotations

from pathlib import Path

import polars as pl

from epispectra.data.sources import Source
from epispectra.util.logging import get_logger

_LOG = get_logger(__name__)

_GODMC_COLUMN_MAP: dict[str, str] = {
    "snp": "variant_id",       # GoDMC stores rs/IDs; we'll join on rsID downstream
    "cpg": "cpg_id",
    "beta_a1": "beta",
    "se": "se",
    "pval": "p_value",
    "samplesize": "n_samples",
}


def load_godmc_mqtl(
    csv_path: Path,
    p_value_threshold: float = 5e-8,
    tissue_label: str = "whole_blood",
    column_map: dict[str, str] | None = None,
) -> pl.DataFrame:
    """Load GoDMC mQTL → `methylation_mqtl` schema.

    Parameters
    ----------
    csv_path:
        Path to GoDMC TSV (gzipped acceptable). Whitespace-delimited.
    p_value_threshold:
        Filter to mQTLs with `p_value <= p_value_threshold`. Default
        `5e-8` (genome-wide significance).
    tissue_label:
        Recorded in the `tissue` column. Default `"whole_blood"`. This is the
        **explicit tissue-mismatch flag** for downstream code — never write
        `tissue="cortex"` for a GoDMC row.
    column_map:
        Override the default GoDMC column names if your file differs.

    Returns
    -------
    pl.DataFrame
        Columns per `docs/v2_03 §11.1 methylation_mqtl`: `variant_id`,
        `cpg_id`, `tissue`, `beta`, `se`, `p_value`, `n_samples`.

    Notes
    -----
    GoDMC's `snp` column is typically a CpG-position-indexed identifier such as
    `chr1:12345:SNP`. We **do not** re-derive `variant_id = chr_pos_ref_alt`
    here because GoDMC does not always ship REF/ALT alleles in its public TSV.
    Downstream code joins GoDMC rows on rsID via dbSNP (`docs/v2_03 §2.4`).
    """
    if not csv_path.exists():
        raise FileNotFoundError(f"GoDMC mQTL file not found: {csv_path}")

    mapping = column_map if column_map is not None else _GODMC_COLUMN_MAP

    _LOG.info("Loading GoDMC mQTL: %s", csv_path)
    df = pl.read_csv(
        csv_path,
        separator="\t",
        has_header=True,
        null_values=["NA", "."],
        infer_schema_length=10000,
    )

    missing = [c for c in mapping if c not in df.columns]
    if missing:
        raise KeyError(
            f"GoDMC file missing expected columns {missing!r}. "
            f"Found columns: {df.columns}. Pass an explicit `column_map` to remap."
        )

    df = (
        df.rename(mapping)
        .select(list(mapping.values()))
        .filter(pl.col("p_value") <= p_value_threshold)
        .with_columns(
            pl.lit(tissue_label).alias("tissue"),
            pl.col("beta").cast(pl.Float32),
            pl.col("se").cast(pl.Float32),
            pl.col("p_value").cast(pl.Float64),
            pl.col("n_samples").cast(pl.Int32),
            pl.lit(Source.GODMC.value).alias("source_dataset"),
        )
        .select(
            "variant_id", "cpg_id", "tissue",
            "beta", "se", "p_value", "n_samples", "source_dataset",
        )
    )

    _LOG.info("GoDMC: %d mQTL rows after p<=%.2e filter", df.height, p_value_threshold)
    return df
