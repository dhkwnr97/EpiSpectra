"""Paired bootstrap on ΔAUPRC (and analogous paired metrics).

Per `docs/v2_04 §4`:

    Bootstrap 95% confidence intervals over the test-half variants
    (B = 1000 resamples within tissue strata).

Per `docs/v2_06 §2.2`:

    Paired comparisons across folds (A0 vs A_k on identical folds),
    not unpaired t-tests.

Two distinct functions here serve two distinct use cases:

1. `paired_bootstrap_delta_perfold` — bootstrap over CV folds (per `docs/v2_06`).
   Use when comparing two ablation configurations on the same CV folds.
2. `stratified_paired_bootstrap` — bootstrap over test samples, stratified by
   tissue. Use when computing a CI on a single metric for one held-out test set.

§0.5 reference cross-check: each implementation has a `scipy.stats.bootstrap`
parity test on a small synthetic dataset (`tests/test_stats_bootstrap.py`).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt

from epispectra.util.seeds import SEED

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]
ObjectArray = npt.NDArray[Any]


def paired_bootstrap_delta_perfold(
    metric_a_per_fold: FloatArray,
    metric_b_per_fold: FloatArray,
    n_boot: int = 1000,
    confidence_level: float = 0.95,
    seed: int = SEED,
) -> tuple[float, float, float]:
    """Paired bootstrap on `metric_a − metric_b` across folds.

    Algorithm:
        1. Compute per-fold differences `d_k = m_a[k] − m_b[k]`.
        2. Resample fold indices with replacement `B` times.
        3. For each resample, compute the mean of the resampled differences.
        4. Return `(delta_mean, ci_low, ci_high)` from the percentile method.

    Parameters
    ----------
    metric_a_per_fold, metric_b_per_fold:
        Shape `(K,)` arrays of the metric value on each of `K` folds.
    n_boot:
        Number of bootstrap resamples. Default 1000 per blueprint.
    confidence_level:
        Width of the CI (default 0.95 → 2.5%/97.5% percentiles).
    seed:
        RNG seed for reproducibility.

    Returns
    -------
    (delta_mean, ci_low, ci_high)
        `delta_mean` is the unweighted average of per-fold differences (the
        point estimate). CI bounds are the empirical percentiles of the
        bootstrap distribution of resample means.

    Notes
    -----
    "Paired" means we resample fold INDICES, not samples within a fold. This
    preserves the correlation between A and B that arises from running them
    on the same fold partitions, and is the correct procedure when comparing
    two ablation configs that share the CV split.
    """
    a = np.asarray(metric_a_per_fold, dtype=np.float64)
    b = np.asarray(metric_b_per_fold, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: a={a.shape}, b={b.shape}")
    if a.ndim != 1:
        raise ValueError(f"expected 1-D per-fold arrays, got shape {a.shape}")
    K = a.shape[0]
    if K < 2:
        raise ValueError(f"need at least 2 folds, got {K}")
    if not (0.0 < confidence_level < 1.0):
        raise ValueError(f"confidence_level must be in (0, 1), got {confidence_level}")

    rng = np.random.default_rng(seed)
    diffs = a - b
    delta_mean = float(diffs.mean())

    boot_means = np.empty(n_boot, dtype=np.float64)
    for b_idx in range(n_boot):
        idx = rng.integers(0, K, size=K)
        boot_means[b_idx] = float(diffs[idx].mean())

    half_alpha = (1.0 - confidence_level) / 2.0
    ci_low = float(np.quantile(boot_means, half_alpha))
    ci_high = float(np.quantile(boot_means, 1.0 - half_alpha))
    return delta_mean, ci_low, ci_high


def stratified_paired_bootstrap(
    y_true: IntArray,
    y_score: FloatArray,
    strata: ObjectArray,
    metric_fn: Callable[[IntArray, FloatArray], float],
    n_boot: int = 1000,
    confidence_level: float = 0.95,
    seed: int = SEED,
) -> tuple[float, float, float]:
    """Stratified bootstrap of a single-metric CI on the test set.

    Within each stratum (tissue), resample indices with replacement preserving
    stratum size. Concatenate across strata, recompute `metric_fn(y_true_boot,
    y_score_boot)`, repeat `n_boot` times.

    Parameters
    ----------
    y_true, y_score:
        Shape `(n,)`.
    strata:
        Shape `(n,)` stratum label per sample (e.g. tissue).
    metric_fn:
        Callable `(y_true, y_score) → float`. Use `auprc`, `auroc`, or
        `expected_calibration_error` from `epispectra.stats.metrics`.
    n_boot, confidence_level, seed:
        Standard bootstrap knobs.

    Returns
    -------
    (point_estimate, ci_low, ci_high)
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    y_score = np.asarray(y_score, dtype=np.float64)
    strata = np.asarray(strata)
    if not (len(y_true) == len(y_score) == len(strata)):
        raise ValueError(
            f"length mismatch: y_true={len(y_true)}, y_score={len(y_score)}, strata={len(strata)}"
        )
    if not (0.0 < confidence_level < 1.0):
        raise ValueError(f"confidence_level must be in (0, 1), got {confidence_level}")

    point = float(metric_fn(y_true, y_score))

    rng = np.random.default_rng(seed)
    unique = np.unique(strata)
    stratum_indices = [np.where(strata == s)[0] for s in unique]

    boot_vals = np.empty(n_boot, dtype=np.float64)
    for b_idx in range(n_boot):
        resampled_idx_chunks = [
            rng.choice(idx, size=len(idx), replace=True) for idx in stratum_indices
        ]
        idx = np.concatenate(resampled_idx_chunks)
        boot_vals[b_idx] = float(metric_fn(y_true[idx], y_score[idx]))

    # Drop NaN bootstrap values (e.g. all-one-class resamples for AUPRC).
    boot_vals = boot_vals[np.isfinite(boot_vals)]
    if boot_vals.size == 0:
        return point, float("nan"), float("nan")

    half_alpha = (1.0 - confidence_level) / 2.0
    ci_low = float(np.quantile(boot_vals, half_alpha))
    ci_high = float(np.quantile(boot_vals, 1.0 - half_alpha))
    return point, ci_low, ci_high
