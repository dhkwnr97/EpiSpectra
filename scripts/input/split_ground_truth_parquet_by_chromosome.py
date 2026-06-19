#!/usr/bin/env python3
r"""
* only autosomes (chr1~chr22) are used for training and calibration:
uv run python scripts/input/split_ground_truth_parquet_by_chromosome.py \
  --labels epispectra_data/processed/ground_truth/union_ms_bcell_plus_mpravardb_hg38.parquet \
  --test-chroms chr8 chr22 \
  --out-dir epispectra_data/processed/labels \
  --prefix ground_truth.union_ms_mpra

* When you want to specify --train-chroms:
uv run python scripts/input/split_ground_truth_parquet_by_chromosome.py \
  --labels epispectra_data/processed/ground_truth/union_ms_bcell_plus_mpravardb_hg38.parquet \
  --test-chroms chr8 chr22 \
  --train-chroms chr1 chr2 chr3 chr4 chr5 chr6 chr7 chr9 chr10 chr11 chr12 chr13 chr14 chr15 chr16 chr17 chr18 chr19 chr20 chr21 \
  --out-dir epispectra_data/processed/labels \
  --prefix ground_truth.union_ms_mpra

* For special studies that include chrX:
uv run python scripts/input/split_ground_truth_parquet_by_chromosome.py \
  --labels epispectra_data/processed/ground_truth/union_ms_bcell_plus_mpravardb_hg38.parquet \
  --test-chroms chr8 chr22 \
  --chromosome-scope autosomes_x \
  --out-dir epispectra_data/processed/labels \
  --prefix ground_truth.union_ms_mpra.autosomes_x

"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import polars as pl

AUTOSOMES = tuple(f"chr{i}" for i in range(1, 23))
AUTOSOMES_X = AUTOSOMES + ("chrX",)
AUTOSOMES_XY = AUTOSOMES + ("chrX", "chrY")


def normalize_chromosome(x: str) -> str:
    """Normalize chromosome values to chr-prefixed format."""
    x = str(x).strip()
    if x.startswith("chr"):
        return x
    return f"chr{x}"


def get_allowed_chromosomes(chromosome_scope: str) -> set[str] | None:
    """Return allowed conventional chromosomes. None means allow all chromosomes."""
    if chromosome_scope == "autosomes":
        return set(AUTOSOMES)
    if chromosome_scope == "autosomes_x":
        return set(AUTOSOMES_X)
    if chromosome_scope == "autosomes_xy":
        return set(AUTOSOMES_XY)
    if chromosome_scope == "all":
        return None
    raise ValueError(f"Unsupported chromosome_scope: {chromosome_scope}")


def parse_chroms(values: list[str] | None) -> set[str] | None:
    """Parse CLI chromosome list into normalized chr-prefixed set."""
    if values is None:
        return None
    return {normalize_chromosome(v) for v in values}


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Split ground-truth parquet into chromosome-holdout test and "
            "train/calibration sets, with optional conventional chromosome filtering."
        )
    )
    parser.add_argument(
        "--labels",
        required=True,
        type=Path,
        help="Input ground-truth parquet, e.g. ground_truth.gm12878_mpra.parquet",
    )
    parser.add_argument(
        "--test-chroms",
        nargs="+",
        required=True,
        help="Holdout chromosomes, e.g. chr8 chr22 or 8 22",
    )
    parser.add_argument(
        "--train-chroms",
        nargs="+",
        default=None,
        help=(
            "Training/calibration chromosomes. "
            "Default: conventional autosomes chr1-chr22 excluding --test-chroms."
        ),
    )
    parser.add_argument(
        "--chromosome-scope",
        choices=["autosomes", "autosomes_x", "autosomes_xy", "all"],
        default="autosomes",
        help=(
            "Filter to conventional chromosomes before splitting. "
            "Default: autosomes = chr1-chr22 only. "
            "This removes alt contigs such as chr17_KI270857v1_alt."
        ),
    )
    parser.add_argument(
        "--out-dir",
        required=True,
        type=Path,
        help="Output directory",
    )
    parser.add_argument(
        "--prefix",
        default="ground_truth.gm12878_mpra",
        help="Output filename prefix",
    )

    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    test_chroms = parse_chroms(args.test_chroms)
    allowed_chroms = get_allowed_chromosomes(args.chromosome_scope)

    if args.train_chroms is None:
        if allowed_chroms is None:
            raise ValueError(
                "--train-chroms is required when --chromosome-scope all is used. "
                "Otherwise train would include every non-test chromosome/contig."
            )
        train_chroms = set(allowed_chroms) - set(test_chroms)
    else:
        train_chroms = parse_chroms(args.train_chroms)

    overlap = set(test_chroms) & set(train_chroms)
    if overlap:
        raise ValueError(f"Chromosomes cannot be both train and test: {sorted(overlap)}")

    if allowed_chroms is not None:
        invalid_test = set(test_chroms) - allowed_chroms
        invalid_train = set(train_chroms) - allowed_chroms
        if invalid_test:
            raise ValueError(
                f"--test-chroms contains chromosomes outside --chromosome-scope={args.chromosome_scope}: "
                f"{sorted(invalid_test)}"
            )
        if invalid_train:
            raise ValueError(
                f"--train-chroms contains chromosomes outside --chromosome-scope={args.chromosome_scope}: "
                f"{sorted(invalid_train)}"
            )

    df_raw = pl.read_parquet(args.labels)

    if "chromosome" not in df_raw.columns:
        raise ValueError("Input parquet must contain a 'chromosome' column.")
    if "label" not in df_raw.columns:
        raise ValueError("Input parquet must contain a 'label' column.")

    df = df_raw.with_columns(
        pl.col("chromosome")
        .cast(pl.Utf8)
        .map_elements(normalize_chromosome, return_dtype=pl.Utf8)
        .alias("chromosome")
    )

    n_before_scope_filter = df.height

    if allowed_chroms is not None:
        excluded_df = df.filter(~pl.col("chromosome").is_in(allowed_chroms))
        df = df.filter(pl.col("chromosome").is_in(allowed_chroms))
    else:
        excluded_df = df.head(0)

    test_df = df.filter(pl.col("chromosome").is_in(test_chroms))
    train_cal_df = df.filter(pl.col("chromosome").is_in(train_chroms))
    unused_df = df.filter(
        ~pl.col("chromosome").is_in(test_chroms)
        & ~pl.col("chromosome").is_in(train_chroms)
    )

    if test_df.height == 0:
        raise ValueError(f"Test split is empty. Check --test-chroms={sorted(test_chroms)}")
    if train_cal_df.height == 0:
        raise ValueError(f"Train/calibration split is empty. Check --train-chroms={sorted(train_chroms)}")

    test_suffix = "_".join(sorted(test_chroms, key=lambda c: (len(c), c)))
    train_suffix = "_".join(sorted(train_chroms, key=lambda c: (len(c), c)))

    test_path = args.out_dir / f"{args.prefix}.test_{test_suffix}.parquet"
    train_cal_path = args.out_dir / f"{args.prefix}.train_calibration.parquet"
    excluded_path = args.out_dir / f"{args.prefix}.excluded_non_scope.parquet"
    unused_path = args.out_dir / f"{args.prefix}.unused_in_scope.parquet"
    split_manifest_path = args.out_dir / f"{args.prefix}.split_summary.tsv"

    test_df.write_parquet(test_path)
    train_cal_df.write_parquet(train_cal_path)

    if excluded_df.height > 0:
        excluded_df.write_parquet(excluded_path)
    if unused_df.height > 0:
        unused_df.write_parquet(unused_path)

    summary_df = pl.concat(
        [
            train_cal_df.with_columns(pl.lit("train_calibration").alias("split")),
            test_df.with_columns(pl.lit("test").alias("split")),
            excluded_df.with_columns(pl.lit("excluded_non_scope").alias("split")),
            unused_df.with_columns(pl.lit("unused_in_scope").alias("split")),
        ],
        how="diagonal_relaxed",
    )

    summary = (
        summary_df
        .group_by(["split", "chromosome", "label"])
        .len()
        .sort(["split", "chromosome", "label"])
    )

    summary.write_csv(split_manifest_path, separator="\t")

    print(f"[OK] input rows: {n_before_scope_filter}")
    print(f"[OK] chromosome scope: {args.chromosome_scope}")
    print(f"[OK] rows after scope filter: {df.height}")
    print(f"[OK] excluded non-scope rows: {excluded_df.height}")
    print(f"[OK] unused in-scope rows: {unused_df.height}")
    print(f"[OK] train/calibration rows: {train_cal_df.height}")
    print(f"[OK] test rows: {test_df.height}")
    print(f"[OK] train chromosomes: {', '.join(sorted(train_chroms, key=lambda c: (len(c), c)))}")
    print(f"[OK] test chromosomes: {', '.join(sorted(test_chroms, key=lambda c: (len(c), c)))}")
    print(f"[OK] wrote: {train_cal_path}")
    print(f"[OK] wrote: {test_path}")
    print(f"[OK] wrote: {split_manifest_path}")

    if excluded_df.height > 0:
        print(f"[OK] wrote excluded non-scope rows: {excluded_path}")
    if unused_df.height > 0:
        print(f"[WARN] wrote unused in-scope rows: {unused_path}", file=sys.stderr)

    print("\n[Label count summary]")
    print(summary)


if __name__ == "__main__":
    main()