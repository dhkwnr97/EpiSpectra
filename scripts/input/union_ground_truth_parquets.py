#!/usr/bin/env python3
"""
Union multiple EpiSpectra ground-truth parquet/tsv/csv files into one stacked dataset.

This script intentionally STACKS rows rather than collapsing labels, because MPRA labels are
context-dependent: the same variant can have different labels in different biosamples, diseases,
or MPRA studies.

Primary key for exact duplicate removal defaults to:
  variant_id, biosample, disease, source_dataset, MPRA_study

Conflict detection is reported for a looser biological key:
  variant_id, biosample, disease

If labels conflict under that looser key, they are not automatically resolved; inspect the
conflict report and decide whether to keep study-specific rows or collapse labels manually.

uv run python scripts/input/build_ground_truth_mpravardb_crossmap.py \
  --input epispectra_data/raw/ground_truth/MPRAVarDB/All_MPRA_Data.csv \
  --chain epispectra_data/raw/annotation/ucsc_conservation/hg19ToHg38.over.chain.gz \
  --ref-fasta epispectra_data/raw/reference/hg38/hg38.fa.gz \
  --genome-strategy hg38_plus_lifted_hg19 \
  --label-rule fdr \
  --alpha 0.05 \
  --variant-type snv \
  --out epispectra_data/processed/ground_truth/mpravardb_hg38_plus_lifted_hg19.parquet \
  --liftover-failures epispectra_data/processed/ground_truth/mpravardb_hg19_liftover_failures.tsv \
  --summary-json epispectra_data/processed/ground_truth/mpravardb_hg38_plus_lifted_hg19.summary.json

"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import polars as pl

CANONICAL_COLUMNS: list[tuple[str, pl.DataType]] = [
    ("variant_id", pl.Utf8),
    ("label", pl.Int8),
    ("chromosome", pl.Utf8),
    ("position", pl.Int64),
    ("ref", pl.Utf8),
    ("alt", pl.Utf8),
    ("rsid", pl.Utf8),
    ("tag_variant", pl.Utf8),
    ("disease", pl.Utf8),
    ("ancestry", pl.Utf8),
    ("tissue", pl.Utf8),
    ("biosample", pl.Utf8),
    ("assay", pl.Utf8),
    ("mpra_log2_nr_over_ref", pl.Float64),
    ("mpra_nr_over_ref", pl.Float64),
    ("abs_mpra_log2_nr_over_ref", pl.Float64),
    ("mpra_log2_alt_over_ref", pl.Float64),
    ("mpra_alt_over_ref", pl.Float64),
    ("abs_mpra_log2_alt_over_ref", pl.Float64),
    ("allelic_change", pl.Float64),
    ("p_value", pl.Float64),
    ("pFDR", pl.Float64),
    ("effect_direction", pl.Utf8),
    ("label_type", pl.Utf8),
    ("label_rule", pl.Utf8),
    ("source_dataset", pl.Utf8),
    ("source_doi", pl.Utf8),
    ("source_url", pl.Utf8),
    ("source_table", pl.Utf8),
    ("coordinate_source_table", pl.Utf8),
    ("tag_metadata_source_table", pl.Utf8),
    ("coordinate_build", pl.Utf8),
    ("description", pl.Utf8),
    ("MPRA_study", pl.Utf8),
    ("compare_nrvsr", pl.Utf8),
    ("nonref_allele", pl.Utf8),
    ("assay_ref_allele", pl.Utf8),
    ("coordinate_join_status", pl.Utf8),
    ("allele_orientation_status", pl.Utf8),
    ("parsed_rsid_matches_snp", pl.Boolean),
    ("assay_ref_matches_genome_ref", pl.Boolean),
    ("nonref_in_table2_alt", pl.Boolean),
    ("ancestry_filter_mode", pl.Utf8),
    ("gwas_has_european_text", pl.Boolean),
    ("gwas_strict_eur_text", pl.Boolean),
    ("gwas_sample_text", pl.Utf8),
    ("study_accession", pl.Utf8),
    ("pubmedid", pl.Utf8),
    ("first_author", pl.Utf8),
    ("journal", pl.Utf8),
    ("study", pl.Utf8),
    ("mapped_trait", pl.Utf8),
    ("context", pl.Utf8),
    ("pFDR_threshold", pl.Float64),
    ("fold_change_threshold", pl.Float64),
    ("log2_fold_change_threshold", pl.Float64),
    ("ground_truth_source_id", pl.Utf8),
]

CANONICAL_NAMES = [name for name, _ in CANONICAL_COLUMNS]
CANONICAL_DTYPES = dict(CANONICAL_COLUMNS)


def read_any(path: Path) -> pl.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        return pl.read_parquet(path)
    if suffix in {".tsv", ".tab"}:
        return pl.read_csv(path, separator="\t", infer_schema_length=10000)
    if suffix == ".csv":
        return pl.read_csv(path, infer_schema_length=10000)
    raise ValueError(f"Unsupported input suffix {suffix!r}: {path}")


def canonicalize(df: pl.DataFrame, source_id: str) -> pl.DataFrame:
    """Add missing canonical columns, cast types, and normalize shared naming."""
    # Harmonize MPRAVarDB alt/ref naming to the Granitto-style generic columns when possible.
    if "mpra_log2_nr_over_ref" not in df.columns and "mpra_log2_alt_over_ref" in df.columns:
        df = df.with_columns(pl.col("mpra_log2_alt_over_ref").alias("mpra_log2_nr_over_ref"))
    if "mpra_nr_over_ref" not in df.columns and "mpra_alt_over_ref" in df.columns:
        df = df.with_columns(pl.col("mpra_alt_over_ref").alias("mpra_nr_over_ref"))
    if "abs_mpra_log2_nr_over_ref" not in df.columns and "abs_mpra_log2_alt_over_ref" in df.columns:
        df = df.with_columns(pl.col("abs_mpra_log2_alt_over_ref").alias("abs_mpra_log2_nr_over_ref"))

    if "ground_truth_source_id" not in df.columns:
        df = df.with_columns(pl.lit(source_id).alias("ground_truth_source_id"))

    exprs = []
    for name, dtype in CANONICAL_COLUMNS:
        if name in df.columns:
            exprs.append(pl.col(name).cast(dtype, strict=False).alias(name))
        else:
            exprs.append(pl.lit(None, dtype=dtype).alias(name))
    return df.select(exprs)


def write_any(df: pl.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        df.write_parquet(path)
    elif suffix in {".tsv", ".tab"}:
        df.write_csv(path, separator="\t")
    elif suffix == ".csv":
        df.write_csv(path)
    else:
        raise ValueError(f"Unsupported output suffix {suffix!r}; use .parquet, .tsv, or .csv")


def csv_safe(df: pl.DataFrame) -> pl.DataFrame:
    """Convert nested columns to strings so Polars can write CSV/TSV."""
    def to_json_str(x) -> str:
        # map_elements passes list-type elements as polars.Series
        if hasattr(x, "to_list"):
            x = x.to_list()
        return json.dumps(x, ensure_ascii=False)

    exprs = []
    for name, dtype in df.schema.items():
        if isinstance(dtype, pl.Struct):
            exprs.append(pl.col(name).struct.json_encode().alias(name))
        elif isinstance(dtype, (pl.List, pl.Array)):
            exprs.append(
                pl.col(name)
                .map_elements(to_json_str, return_dtype=pl.Utf8)
                .alias(name)
            )
        else:
            exprs.append(pl.col(name))
    return df.select(exprs)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", nargs="+", type=Path, required=True, help="Input ground-truth parquet/tsv/csv files")
    parser.add_argument("--source-ids", nargs="+", default=None, help="Optional source IDs matching --inputs order")
    parser.add_argument("--out", type=Path, required=True, help="Output union parquet/tsv/csv path")
    parser.add_argument("--summary-json", type=Path, default=None, help="Optional summary JSON path")
    parser.add_argument("--conflicts-tsv", type=Path, default=None, help="Optional conflict report TSV path")
    parser.add_argument("--no-dedup", action="store_true", help="Do not remove exact duplicate biological/source rows")
    args = parser.parse_args()

    if args.source_ids is not None and len(args.source_ids) != len(args.inputs):
        raise ValueError("--source-ids length must match --inputs length")
    source_ids = args.source_ids or [p.stem for p in args.inputs]

    frames = []
    per_input = []
    for path, source_id in zip(args.inputs, source_ids):
        raw = read_any(path)
        canon = canonicalize(raw, source_id=source_id)
        frames.append(canon)
        per_input.append({
            "path": str(path),
            "source_id": source_id,
            "rows": raw.height,
            "columns": raw.width,
            "positive_labels": int(canon.get_column("label").fill_null(0).sum()),
            "negative_labels": int((canon.get_column("label") == 0).sum()),
        })

    union = pl.concat(frames, how="vertical_relaxed")
    rows_before_dedup = union.height

    exact_key = ["variant_id", "biosample", "disease", "source_dataset", "MPRA_study"]
    if not args.no_dedup:
        union = union.unique(subset=exact_key, keep="first")

    # Detect possible label conflicts under a looser biological key.
    loose_key = ["variant_id", "biosample", "disease"]
    conflicts = (
        union
        .filter(pl.col("label").is_not_null())
        .group_by(loose_key)
        .agg([
            pl.len().alias("n_rows"),
            pl.col("label").n_unique().alias("n_label_values"),
            pl.col("label").unique().sort().cast(pl.List(pl.Utf8)).alias("labels"),
            pl.col("source_dataset").unique().sort().alias("source_datasets"),
            pl.col("ground_truth_source_id").unique().sort().alias("ground_truth_source_ids"),
            pl.col("MPRA_study").unique().sort().alias("mpra_studies"),
        ])
        .filter(pl.col("n_label_values") > 1)
        .sort(["variant_id", "biosample", "disease"])
    )

    write_any(union.sort(["variant_id", "biosample", "disease", "source_dataset"]), args.out)
    if args.conflicts_tsv is not None:
        args.conflicts_tsv.parent.mkdir(parents=True, exist_ok=True)
        csv_safe(conflicts).write_csv(args.conflicts_tsv, separator="\t")

    summary = {
        "inputs": per_input,
        "rows_before_dedup": rows_before_dedup,
        "rows_after_dedup": union.height,
        "positive_labels": int(union.get_column("label").fill_null(0).sum()),
        "negative_labels": int((union.get_column("label") == 0).sum()),
        "n_unique_variants": union.get_column("variant_id").n_unique(),
        "n_unique_biosamples": union.get_column("biosample").n_unique(),
        "n_unique_diseases": union.get_column("disease").n_unique(),
        "n_conflict_groups_variant_biosample_disease": conflicts.height,
        "dedup_key": exact_key,
        "conflict_key": loose_key,
        "biological_warning": (
            "This is a stacked multi-context ground-truth table. Do not describe it as pure MS-B-cell-EUR "
            "ground truth after adding MPRAVarDB unless the MPRAVarDB rows are explicitly filtered to that context."
        ),
    }
    if args.summary_json is not None:
        args.summary_json.parent.mkdir(parents=True, exist_ok=True)
        args.summary_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Wrote: {args.out}")
    if args.conflicts_tsv is not None:
        print(f"Wrote conflicts: {args.conflicts_tsv}")
    if args.summary_json is not None:
        print(f"Wrote summary: {args.summary_json}")


if __name__ == "__main__":
    main()
