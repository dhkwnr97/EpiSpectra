"""Chromosome holdout + tissue-stratified calibration split."""

from __future__ import annotations

import polars as pl
import pytest

from epispectra.cv.holdout import (
    EXPANDED_HOLDOUT_CHROMOSOMES,
    HOLDOUT_CHROMOSOMES,
    TRAIN_CHROMOSOMES,
    assert_no_chromosome_leak,
    chromosome_holdout,
    split_holdout_for_calibration,
)


def _toy_variants() -> pl.DataFrame:
    chroms = []
    positions = []
    tissues = []
    for chrom in [f"chr{i}" for i in (1, 2, 8, 18, 22)]:
        for t in ("cortex", "IMR-90", "LCL"):
            for i in range(300):
                chroms.append(chrom)
                positions.append(i * 10_000 + 1)
                tissues.append(t)
    return pl.DataFrame({"chromosome": chroms, "position": positions, "tissue": tissues})


def test_chr8_chr22_never_in_train() -> None:
    """The most important project invariant."""
    df = _toy_variants()
    train, holdout = chromosome_holdout(df)
    train_chroms = set(train["chromosome"].unique().to_list())
    assert "chr8" not in train_chroms
    assert "chr22" not in train_chroms
    assert "chr1" in train_chroms
    assert "chr2" in train_chroms


def test_default_holdout_chromosomes() -> None:
    assert HOLDOUT_CHROMOSOMES == ("chr8", "chr22")
    assert "chr8" in EXPANDED_HOLDOUT_CHROMOSOMES
    assert "chr18" in EXPANDED_HOLDOUT_CHROMOSOMES
    assert "chr22" in EXPANDED_HOLDOUT_CHROMOSOMES


def test_train_holdout_disjoint() -> None:
    df = _toy_variants()
    train, holdout = chromosome_holdout(df)
    train_chroms = set(train["chromosome"].unique().to_list())
    holdout_chroms = set(holdout["chromosome"].unique().to_list())
    assert train_chroms.isdisjoint(holdout_chroms)


def test_assert_no_chromosome_leak_raises_on_overlap() -> None:
    df = pl.DataFrame({"chromosome": ["chr1", "chr8"]})
    with pytest.raises(ValueError, match="chromosome leak"):
        assert_no_chromosome_leak(df, df)


def test_expanded_holdout_includes_chr18() -> None:
    df = _toy_variants()
    train, holdout = chromosome_holdout(df, holdout_chroms=EXPANDED_HOLDOUT_CHROMOSOMES)
    assert "chr18" not in train["chromosome"].unique().to_list()
    assert "chr18" in holdout["chromosome"].unique().to_list()


def test_train_chromosomes_blueprint_match() -> None:
    """Sanity-check the canonical TRAIN_CHROMOSOMES list against the
    docs/v2_04 §3.4 split diagram."""
    expected = set(f"chr{i}" for i in [1, 2, 3, 4, 5, 6, 7,
                                       9, 10, 11, 12, 13, 14, 15,
                                       16, 17, 18, 19, 20, 21]) | {"chrX", "chrY"}
    assert set(TRAIN_CHROMOSOMES) == expected


# ----- Calibration / test split -----

def test_split_holdout_tissue_stratified() -> None:
    df = _toy_variants()
    _, holdout = chromosome_holdout(df)
    result = split_holdout_for_calibration(holdout, n_cal_min_per_group=200)
    # Default 50/50 split, 600 per tissue × 2 tissues × 2 chroms = 1200 per tissue, /2 = 600 each
    # Actually toy has 300 per (chrom, tissue) × 2 holdout chroms × 3 tissues = 1800 holdout / 3 = 600 per tissue
    # 50/50 → 300 per tissue in cal, 300 per tissue in test
    for tissue in ("cortex", "IMR-90", "LCL"):
        cal_count = result.calibration.filter(pl.col("tissue") == tissue).height
        test_count = result.test.filter(pl.col("tissue") == tissue).height
        assert cal_count + test_count > 0
        # 50/50 within rounding tolerance
        assert abs(cal_count - test_count) <= 1


def test_split_holdout_undersized_tissue_flagged() -> None:
    """A tissue with too few holdout samples is reported, not silently passed."""
    df = pl.DataFrame({
        "chromosome": ["chr8"] * 100 + ["chr22"] * 100,
        "position": list(range(200)),
        "tissue": ["cortex"] * 50 + ["RareTissue"] * 50 + ["cortex"] * 50 + ["RareTissue"] * 50,
    })
    result = split_holdout_for_calibration(df, n_cal_min_per_group=200)
    assert "RareTissue" in result.tissues_with_undersize or "cortex" in result.tissues_with_undersize


def test_split_holdout_deterministic_with_seed() -> None:
    df = _toy_variants()
    _, holdout = chromosome_holdout(df)
    a = split_holdout_for_calibration(holdout, seed=42)
    b = split_holdout_for_calibration(holdout, seed=42)
    # Compare by sorting both frames the same way to defeat row-order randomness
    a_sorted = a.calibration.sort(["chromosome", "position", "tissue"])
    b_sorted = b.calibration.sort(["chromosome", "position", "tissue"])
    assert a_sorted.equals(b_sorted)
