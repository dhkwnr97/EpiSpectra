from __future__ import annotations

import argparse
import gzip
from pathlib import Path

import polars as pl

DEFAULT_GWAS = Path(
    "epispectra_data/raw/variant/gwas/sle_WangYF_2021/EAS/"
    "33536424-GCST90011866-EFO_0002690.h.tsv.gz"
)
DEFAULT_OUT = Path(
    "epispectra_data/processed/gwas/sle_WangYF2021_EAS_harmonized.parquet"
)

VALID_BASES = ["A", "C", "G", "T"]
CSV_NULLS = ["NA", "NaN", "nan", "N/A", "null", "NULL", ""]

# GWAS Catalog harmonizer success codes.
# 1-8: palindromic resolved cases.
# 10-13: non-palindromic forward/reverse strand resolved cases.
SUCCESS_HM_CODES = [1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13]


def read_header(path: Path) -> list[str]:
    """Read the TSV header from a plain or gzipped summary-statistics file."""
    opener = gzip.open if path.name.endswith((".gz", ".bgz")) else open
    with opener(path, "rt") as f:
        return f.readline().rstrip("\n").split("\t")


def existing(cols: list[str], header: list[str]) -> list[str]:
    """Return requested columns that exist in the current input file."""
    header_set = set(header)
    return [c for c in cols if c in header_set]


def filtered_overrides(overrides: dict[str, pl.DataType], cols: list[str]) -> dict[str, pl.DataType]:
    """Keep schema overrides only for columns passed to read_csv."""
    col_set = set(cols)
    return {k: v for k, v in overrides.items() if k in col_set}


def read_selected_csv(
    path: Path,
    usecols: list[str],
    schema_overrides: dict[str, pl.DataType],
) -> pl.DataFrame:
    """Read selected columns with robust null parsing and explicit dtypes."""
    return pl.read_csv(
        path,
        separator="\t",
        columns=usecols,
        null_values=CSV_NULLS,
        infer_schema_length=10000,
        schema_overrides=filtered_overrides(schema_overrides, usecols),
    )


def detect_mode(header: list[str]) -> str:
    """
    Detect GWAS Catalog summary-stat format.

    Modes:
    - full_hm_effect:
        Has hm_chrom/hm_pos/hm_alleles/hm_beta.
        Example: SLE WangYF 2021 file.
    - standard_core:
        Has standard core columns. May also have hm_code and hm_coordinate_conversion.
        Example: MS JacobsBM 2026 file.
    """
    h = set(header)

    full_hm_required = {
        "hm_chrom",
        "hm_pos",
        "hm_other_allele",
        "hm_effect_allele",
        "hm_beta",
    }

    standard_required = {
        "chromosome",
        "base_pair_location",
        "effect_allele",
        "other_allele",
        "beta",
        "standard_error",
        "p_value",
    }

    if full_hm_required.issubset(h):
        return "full_hm_effect"

    if standard_required.issubset(h):
        return "standard_core"

    raise ValueError(
        "Could not detect a supported GWAS summary-statistics format. "
        f"Header columns: {header}"
    )


def build_full_hm_effect_df(path: Path, header: list[str]) -> pl.DataFrame:
    """
    Build canonical GWAS dataframe from full hm_* harmonized effect columns.

    This mode should be used when hm_beta and hm_effect_allele exist.
    Rows with failed harmonization or missing hm_beta are removed later.
    """
    usecols = existing(
        [
            "hm_variant_id",
            "hm_rsid",
            "hm_chrom",
            "hm_pos",
            "hm_other_allele",
            "hm_effect_allele",
            "hm_beta",
            "hm_effect_allele_frequency",
            "hm_code",
            "standard_error",
            "p_value",
            "variant_id",
            "rsid",
        ],
        header,
    )

    df0 = read_selected_csv(
        path,
        usecols,
        {
            "hm_variant_id": pl.Utf8,
            "hm_rsid": pl.Utf8,
            "hm_chrom": pl.Utf8,
            "hm_pos": pl.Int64,
            "hm_other_allele": pl.Utf8,
            "hm_effect_allele": pl.Utf8,
            "hm_beta": pl.Float64,
            "hm_effect_allele_frequency": pl.Float64,
            "hm_code": pl.Int64,
            "standard_error": pl.Float64,
            "p_value": pl.Float64,
            "variant_id": pl.Utf8,
            "rsid": pl.Utf8,
        },
    )

    if "hm_code" in df0.columns:
        df0 = df0.filter(pl.col("hm_code").is_in(SUCCESS_HM_CODES))

    gwas_variant_expr = (
        pl.col("hm_variant_id").cast(pl.Utf8).alias("gwas_variant_id")
        if "hm_variant_id" in df0.columns
        else (
            pl.col("variant_id").cast(pl.Utf8).alias("gwas_variant_id")
            if "variant_id" in df0.columns
            else pl.lit(None, dtype=pl.Utf8).alias("gwas_variant_id")
        )
    )

    rsid_expr = (
        pl.col("hm_rsid").cast(pl.Utf8).alias("rsid")
        if "hm_rsid" in df0.columns
        else (
            pl.col("rsid").cast(pl.Utf8).alias("rsid")
            if "rsid" in df0.columns
            else pl.lit(None, dtype=pl.Utf8).alias("rsid")
        )
    )

    eaf_expr = (
        pl.col("hm_effect_allele_frequency").cast(pl.Float64).alias("eaf")
        if "hm_effect_allele_frequency" in df0.columns
        else pl.lit(None, dtype=pl.Float64).alias("eaf")
    )

    return df0.select(
        [
            pl.col("hm_chrom").cast(pl.Utf8).alias("chromosome_raw"),
            pl.col("hm_pos").cast(pl.Int64).alias("position"),
            pl.col("hm_other_allele").str.to_uppercase().alias("other_allele"),
            pl.col("hm_effect_allele").str.to_uppercase().alias("effect_allele"),
            pl.col("hm_beta").cast(pl.Float64).alias("beta"),
            pl.col("standard_error").cast(pl.Float64).alias("se"),
            eaf_expr,
            pl.col("p_value").cast(pl.Float64).alias("p_value"),
            gwas_variant_expr,
            rsid_expr,
        ]
    )


def build_standard_core_df(path: Path, header: list[str]) -> pl.DataFrame:
    """
    Build canonical GWAS dataframe from standard core columns.

    This handles GWAS Catalog .h.tsv.gz files that contain:
    chromosome, base_pair_location, effect_allele, other_allele, beta,
    standard_error, p_value, rsid, hm_coordinate_conversion, hm_code, variant_id.
    """
    usecols = existing(
        [
            "chromosome",
            "base_pair_location",
            "effect_allele",
            "other_allele",
            "beta",
            "standard_error",
            "effect_allele_frequency",
            "p_value",
            "rsid",
            "variant_id",
            "hm_code",
            "hm_coordinate_conversion",
        ],
        header,
    )

    required = {
        "chromosome",
        "base_pair_location",
        "effect_allele",
        "other_allele",
        "beta",
        "standard_error",
        "p_value",
    }
    missing = required - set(usecols)
    if missing:
        raise ValueError(f"Missing required standard GWAS columns: {sorted(missing)}")

    df0 = read_selected_csv(
        path,
        usecols,
        {
            "chromosome": pl.Utf8,
            "base_pair_location": pl.Int64,
            "effect_allele": pl.Utf8,
            "other_allele": pl.Utf8,
            "beta": pl.Float64,
            "standard_error": pl.Float64,
            "effect_allele_frequency": pl.Float64,
            "p_value": pl.Float64,
            "rsid": pl.Utf8,
            "variant_id": pl.Utf8,
            "hm_code": pl.Int64,
            "hm_coordinate_conversion": pl.Utf8,
        },
    )

    # If hm_code exists, keep only successfully harmonized rows.
    # If this is a raw non-GWAS-Catalog file without hm_code, no hm_code filter is applied.
    if "hm_code" in df0.columns:
        df0 = df0.filter(pl.col("hm_code").is_in(SUCCESS_HM_CODES))

    eaf_expr = (
        pl.col("effect_allele_frequency").cast(pl.Float64).alias("eaf")
        if "effect_allele_frequency" in df0.columns
        else pl.lit(None, dtype=pl.Float64).alias("eaf")
    )

    gwas_variant_expr = (
        pl.col("variant_id").cast(pl.Utf8).alias("gwas_variant_id")
        if "variant_id" in df0.columns
        else pl.lit(None, dtype=pl.Utf8).alias("gwas_variant_id")
    )

    rsid_expr = (
        pl.col("rsid").cast(pl.Utf8).alias("rsid")
        if "rsid" in df0.columns
        else pl.lit(None, dtype=pl.Utf8).alias("rsid")
    )

    return df0.select(
        [
            pl.col("chromosome").cast(pl.Utf8).alias("chromosome_raw"),
            pl.col("base_pair_location").cast(pl.Int64).alias("position"),
            pl.col("other_allele").str.to_uppercase().alias("other_allele"),
            pl.col("effect_allele").str.to_uppercase().alias("effect_allele"),
            pl.col("beta").cast(pl.Float64).alias("beta"),
            pl.col("standard_error").cast(pl.Float64).alias("se"),
            eaf_expr,
            pl.col("p_value").cast(pl.Float64).alias("p_value"),
            gwas_variant_expr,
            rsid_expr,
        ]
    )


def canonicalize_and_filter(df: pl.DataFrame) -> pl.DataFrame:
    """Create EpiSpectra-compatible canonical IDs and apply final GWAS QC."""
    return (
        df.with_columns(
            pl.when(pl.col("chromosome_raw").str.starts_with("chr"))
            .then(pl.col("chromosome_raw"))
            .otherwise(pl.concat_str([pl.lit("chr"), pl.col("chromosome_raw")]))
            .alias("chromosome")
        )
        .filter(
            pl.col("position").is_not_null()
            & pl.col("other_allele").is_not_null()
            & pl.col("effect_allele").is_not_null()
            & pl.col("beta").is_not_null()
            & pl.col("se").is_not_null()
            & pl.col("p_value").is_not_null()
        )
        .filter(
            (pl.col("other_allele").str.len_chars() == 1)
            & (pl.col("effect_allele").str.len_chars() == 1)
            & pl.col("other_allele").is_in(VALID_BASES)
            & pl.col("effect_allele").is_in(VALID_BASES)
        )
        .with_columns(
            [
                (pl.col("beta") / pl.col("se")).alias("z"),
                pl.concat_str(
                    [
                        pl.col("chromosome"),
                        pl.col("position").cast(pl.Utf8),
                        pl.col("other_allele"),
                        pl.col("effect_allele"),
                    ],
                    separator="_",
                ).alias("variant_id"),
            ]
        )
        .with_columns(pl.col("variant_id").alias("plink2_id"))
        .filter(
            pl.col("beta").is_finite()
            & pl.col("se").is_finite()
            & (pl.col("se") > 0)
            & pl.col("p_value").is_finite()
            & (pl.col("p_value") > 0)
            & (pl.col("p_value") < 1)
            & pl.col("z").is_finite()
        )
        .unique(subset=["variant_id"], keep="first")
        .select(
            [
                "variant_id",
                "plink2_id",
                "gwas_variant_id",
                "rsid",
                "chromosome",
                "position",
                "other_allele",
                "effect_allele",
                "beta",
                "se",
                "z",
                "eaf",
                "p_value",
            ]
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Convert GWAS Catalog summary statistics to an EpiSpectra-compatible "
            "Parquet table with canonical chr_pos_other_effect IDs."
        )
    )
    parser.add_argument("--gwas", type=Path, default=DEFAULT_GWAS)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    header = read_header(args.gwas)
    mode = detect_mode(header)

    print(f"[INFO] Input: {args.gwas}")
    print(f"[INFO] Output: {args.out}")
    print(f"[INFO] Detected mode: {mode}")

    if mode == "full_hm_effect":
        df_raw = build_full_hm_effect_df(args.gwas, header)
    elif mode == "standard_core":
        df_raw = build_standard_core_df(args.gwas, header)
    else:
        raise RuntimeError(f"Unhandled mode: {mode}")

    df = canonicalize_and_filter(df_raw)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(args.out)

    print("shape:", df.shape)
    print("min p:", df["p_value"].min())
    print("max p:", df["p_value"].max())
    print("n unique variant_id:", df["variant_id"].n_unique())
    print("wrote:", args.out)
    print(df.head())


if __name__ == "__main__":
    main()