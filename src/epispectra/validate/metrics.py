"""Metrics of the validation items and their uncertainty."""

from collections.abc import Callable, Sequence
from itertools import pairwise
from typing import cast

import numpy as np
import polars as pl
from numpy.typing import NDArray
from scipy.stats import binom

# Bins [a, b), except the last, which is [0.9, 1.0].
PIP_BINS: tuple[float, ...] = (0.0, 0.01, 0.1, 0.5, 0.9, 1.0)
_ROUNDING = 1e-9  # a PIP may exceed 1 by this much from rounding
_CALIBRATION_SCHEMA: dict[str, type[pl.DataType]] = {
    "bin": pl.String,
    "n": pl.Int64,
    "mean_pip": pl.Float64,
    "frac_causal": pl.Float64,
    "lo": pl.Float64,
    "hi": pl.Float64,
    "within": pl.Boolean,
}


def weighted_auprc_by_chrom(df: pl.DataFrame, score: str, label: str = "label") -> float:
    """AUPRC per chromosome, averaged with the numbers of positives as weights.

    A chromosome without a positive or without a negative is left out; NaN if none is left.
    """
    from sklearn.metrics import average_precision_score  # the `dev` extra

    total, weight = 0.0, 0
    for part in df.partition_by("chrom", maintain_order=True):
        y = part[label].cast(pl.Int8).to_numpy()
        positives = int(y.sum())
        if positives in (0, y.size):
            continue
        total += positives * float(average_precision_score(y, part[score].to_numpy()))
        weight += positives
    return total / weight if weight else float("nan")


class BootstrapInterval(tuple[float, float, float]):
    """``(point estimate, 2.5%, 97.5%)``, with the number of replicates that were dropped."""

    n_boot: int
    n_dropped: int

    def __new__(
        cls, point: float, low: float, high: float, n_boot: int, n_dropped: int
    ) -> "BootstrapInterval":
        self = super().__new__(cls, (point, low, high))
        self.n_boot = n_boot
        self.n_dropped = n_dropped
        return self


def cluster_bootstrap(
    df: pl.DataFrame,
    stat: Callable[[pl.DataFrame], float],
    cluster: str,
    n_boot: int = 2000,
    seed: int = 20270101,
) -> BootstrapInterval:
    """Percentile interval of ``stat`` from resampling whole clusters with replacement.

    Each replicate draws as many values of ``cluster`` as there are and takes all rows of
    each, as often as it was drawn. A replicate whose statistic is NaN is dropped; the
    result holds the number dropped. The point estimate is ``stat(df)``.
    """
    groups = df.with_row_index("__row").group_by(cluster, maintain_order=True).agg("__row")
    rows = [np.asarray(values, dtype=np.int64) for values in groups["__row"].to_list()]
    point = float(stat(df))
    rng = np.random.default_rng(seed)
    replicates = np.full(n_boot, np.nan)
    if rows:
        for i in range(n_boot):
            drawn = rng.integers(0, len(rows), len(rows))
            replicates[i] = stat(df[np.concatenate([rows[k] for k in drawn])])
    kept = replicates[~np.isnan(replicates)]
    low, high = (
        (float(v) for v in np.percentile(kept, [2.5, 97.5]))
        if kept.size
        else (float("nan"), float("nan"))
    )
    return BootstrapInterval(point, low, high, n_boot, n_boot - kept.size)


def pip_bin_index(values: NDArray[np.float64]) -> tuple[NDArray[np.int64], tuple[str, ...]]:
    """The bin of ``PIP_BINS`` of each value, and the labels of the bins.

    A value that is not a number between 0 and 1 is a ``ValueError``.
    """
    if not np.all((values >= -_ROUNDING) & (values <= 1 + _ROUNDING)):  # false for NaN too
        raise ValueError("a PIP is not a number between 0 and 1")
    member = np.searchsorted(PIP_BINS[1:-1], np.clip(values, 0.0, 1.0), side="right")
    last = len(PIP_BINS) - 2
    labels = tuple(
        f"[{low}, {high}{']' if i == last else ')'}"
        for i, (low, high) in enumerate(pairwise(PIP_BINS))
    )
    return member.astype(np.int64), labels


def regions(chrom: Sequence[str], start: Sequence[int], end: Sequence[int]) -> list[str]:
    """For each BED interval, the name of its connected component of overlapping intervals.

    Intervals are connected on one chromosome only, and by sharing a base.
    """
    names = [""] * len(chrom)
    current, right, name = None, 0, ""
    for i in sorted(range(len(chrom)), key=lambda i: (chrom[i], start[i], end[i])):
        if chrom[i] != current or start[i] >= right:
            current, right, name = chrom[i], end[i], f"{chrom[i]}:{start[i]}"
        else:
            right = max(right, end[i])
        names[i] = name
    return names


def binom_interval(n: int, p: float, level: float = 0.998) -> tuple[float, float]:
    """Central ``level`` range of the observed fraction of ``n`` trials with probability ``p``."""
    tail = (1 - level) / 2
    low = float(cast(np.float64, binom.ppf(tail, n, p))) / n
    high = float(cast(np.float64, binom.ppf(1 - tail, n, p))) / n
    return low, high


def calibration_table(
    pip: NDArray[np.float64], causal: NDArray[np.bool_], level: float = 0.998
) -> pl.DataFrame:
    """Fraction of causal variants per PIP bin against the binomial range of its mean PIP.

    A bin without a variant has ``n = 0``, nulls and ``within = true``.
    """
    values = np.asarray(pip, dtype=np.float64)
    truth = np.asarray(causal, dtype=np.bool_)
    if values.shape != truth.shape:
        raise ValueError(f"pip and causal differ in length: {values.size} and {truth.size}")
    member, labels = pip_bin_index(values)
    values = np.clip(values, 0.0, 1.0)
    rows: list[dict[str, object]] = []
    for i, label in enumerate(labels):
        row: dict[str, object] = {name: None for name in _CALIBRATION_SCHEMA}
        row |= {"bin": label, "n": 0, "within": True}
        mask = member == i
        n = int(mask.sum())
        if n:
            mean = min(float(values[mask].mean()), 1.0)
            fraction = int(truth[mask].sum()) / n
            lo, hi = binom_interval(n, mean, level)
            row |= {"n": n, "mean_pip": mean, "frac_causal": fraction, "lo": lo, "hi": hi}
            row["within"] = lo <= fraction <= hi
        rows.append(row)
    return pl.DataFrame(rows, schema=_CALIBRATION_SCHEMA)
