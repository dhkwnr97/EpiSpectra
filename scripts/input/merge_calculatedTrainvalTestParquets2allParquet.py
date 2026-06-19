r"""
Merge calculated train+validation and test parquets into a single all parquet.

Usage:
    uv run python scripts/input/merge_calculatedTrainvalTestParquets2allParquet.py \
    --trainval epispectra_data/processed/features/mpra_gm12878_primary_full/trainval.features.parquet \
    --test epispectra_data/processed/features/mpra_gm12878_primary/test_chr8_chr22.features.parquet \
    --out epispectra_data/processed/features/mpra_gm12878_primary_full/all.features.parquet
"""
import argparse
import polars as pl
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--trainval",
        required=True,
        help="train+validation parquet"
    )

    parser.add_argument(
        "--test",
        required=True,
        help="test parquet"
    )

    parser.add_argument(
        "--out",
        required=True,
        help="merged output parquet"
    )

    args = parser.parse_args()

    df_trainval = pl.read_parquet(args.trainval)
    df_test = pl.read_parquet(args.test)

    print(f"trainval: {df_trainval.shape}")
    print(f"test    : {df_test.shape}")

    df_all = pl.concat(
        [df_trainval, df_test],
        how="diagonal_relaxed"
    )

    print(f"merged  : {df_all.shape}")

    Path(args.out).parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    df_all.write_parquet(args.out)

    print(f"saved -> {args.out}")


if __name__ == "__main__":
    main()