"""Metrics of the validation and their uncertainty."""
# The tests of the plan are kept as it writes them.
# ruff: noqa: E731
# pyright: reportUnknownLambdaType=false

import math

import numpy as np
import polars as pl
import pytest
from scipy.stats import binom

from epispectra.validate.metrics import (
    PIP_BINS,
    binom_interval,
    calibration_table,
    cluster_bootstrap,
    weighted_auprc_by_chrom,
)
from tests.conftest import frame


def test_weighted_auprc_by_chrom():
    df = frame(chrom=["chr2"] * 4 + ["chr4"] * 2 + ["chr6"] * 2, label=[1, 0, 1, 0, 1, 0, 0, 0], s=[0.9, 0.8, 0.7, 0.1, 0.2, 0.9, 0.3, 0.4])
    assert weighted_auprc_by_chrom(df, "s") == pytest.approx((2 * 5 / 6 + 1 * 1 / 2) / 3)      # chr2 5/6, chr4 1/2, chr6 has no positive and is left out


def test_auprc_leaves_out_all_positive_chromosomes_and_is_nan_without_any():
    df = frame(chrom=["chr2", "chr2", "chr4", "chr4"], label=[1, 1, 0, 1], s=[0.1, 0.2, 0.3, 0.4])
    assert weighted_auprc_by_chrom(df, "s") == 1.0
    assert math.isnan(weighted_auprc_by_chrom(df.filter(pl.col("chrom") == "chr2"), "s"))


def test_binom_interval_and_bins():
    lo, hi = binom_interval(1000, 0.5)
    assert (lo, hi) == (binom.ppf(0.001, 1000, 0.5) / 1000, binom.ppf(0.999, 1000, 0.5) / 1000) and lo < 0.5 < hi
    t = calibration_table(np.array([0.005, 0.01, 0.0999, 0.1, 0.5, 0.9, 1.0]), np.array([0, 0, 0, 1, 1, 1, 1], bool))
    assert t["n"].to_list() == [1, 2, 1, 1, 2] and t["frac_causal"].to_list() == [0.0, 0.0, 1.0, 1.0, 1.0]


def test_calibration_table_columns_labels_and_empty_bins():
    t = calibration_table(np.array([0.95, 0.95]), np.array([True, False]), level=0.9)
    assert t.columns == ["bin", "n", "mean_pip", "frac_causal", "lo", "hi", "within"]
    assert t["bin"].to_list() == ["[0.0, 0.01)", "[0.01, 0.1)", "[0.1, 0.5)", "[0.5, 0.9)", "[0.9, 1.0]"]
    assert len(PIP_BINS) == t.height + 1
    empty = t.row(0, named=True)
    assert (empty["n"], empty["mean_pip"], empty["frac_causal"], empty["lo"], empty["hi"]) == (0, None, None, None, None)
    assert empty["within"] is True
    top = t.row(4, named=True)
    assert (top["lo"], top["hi"]) == binom_interval(2, 0.95, 0.9)
    assert top["within"] == (top["lo"] <= 0.5 <= top["hi"])


def test_calibration_table_takes_rounding_above_one_and_refuses_other_values():
    t = calibration_table(np.array([1.0 + 2e-16]), np.array([True]))
    assert t["n"].to_list() == [0, 0, 0, 0, 1] and t["within"].all()
    for bad in (np.array([1.1]), np.array([-0.1]), np.array([np.nan])):
        with pytest.raises(ValueError, match="PIP"):
            calibration_table(bad, np.array([True]))
    with pytest.raises(ValueError, match="length"):
        calibration_table(np.array([0.1, 0.2]), np.array([True]))


def test_cluster_bootstrap_is_paired_and_deterministic():
    df = frame(g=[0, 0, 1, 1, 2, 2], a=[1.0, 2, 3, 4, 5, 6], b=[1.0, 2, 3, 4, 5, 6])
    diff = lambda d: d["a"].mean() - d["b"].mean()
    assert cluster_bootstrap(df, diff, "g", n_boot=200) == (0.0, 0.0, 0.0)
    mean_a = lambda d: d["a"].mean()
    assert cluster_bootstrap(df, mean_a, "g", n_boot=200, seed=1) == cluster_bootstrap(df, mean_a, "g", n_boot=200, seed=1)


def test_cluster_bootstrap_draws_whole_clusters_with_replacement():
    df = frame(g=["a", "b", "b", "c", "c", "c"], x=[1.0, 10, 10, 100, 100, 100])
    seen: list[list[float]] = []

    def total(d: pl.DataFrame) -> float:
        seen.append(d["x"].to_list())
        return float(d["x"].sum())

    point, lo, hi = cluster_bootstrap(df, total, "g", n_boot=300, seed=3)
    assert point == 321.0 and seen[0] == df["x"].to_list()
    for values in seen[1:]:
        # three clusters each time, and every drawn cluster with all of its rows
        assert values.count(10) % 2 == 0 and values.count(100) % 3 == 0
        assert values.count(1) + values.count(10) // 2 + values.count(100) // 3 == 3
    assert any(values.count(100) == 9 for values in seen[1:])  # drawn three times, counted three times
    replicates = [sum(v) for v in seen[1:]]
    assert (lo, hi) == tuple(np.percentile(replicates, [2.5, 97.5]))


def test_cluster_bootstrap_drops_nan_replicates_and_counts_them():
    df = frame(g=[0, 1, 2], x=[1.0, 0.0, 0.0])

    def needs_the_first(d: pl.DataFrame) -> float:
        return float(d["x"].sum()) if d["x"].sum() > 0 else math.nan

    result = cluster_bootstrap(df, needs_the_first, "g", n_boot=500, seed=5)
    point, lo, hi = result
    assert point == 1.0 and 1.0 <= lo <= hi <= 3.0
    assert result.n_boot == 500 and 0.2 < result.n_dropped / 500 < 0.4  # (2/3)**3
    none = cluster_bootstrap(df, lambda d: math.nan, "g", n_boot=10)
    assert all(math.isnan(v) for v in none) and none.n_dropped == 10
