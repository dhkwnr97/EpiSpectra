"""Paired bootstrap CI on ΔAUPRC + stratified bootstrap reproducibility."""

from __future__ import annotations

import numpy as np
import pytest

from epispectra.stats.bootstrap import (
    paired_bootstrap_delta_perfold,
    stratified_paired_bootstrap,
)
from epispectra.stats.metrics import auprc


@pytest.mark.math
def test_paired_bootstrap_reproducible_with_seed() -> None:
    """Same seed → byte-identical CI bounds."""
    a = np.array([0.80, 0.82, 0.79, 0.81, 0.83])
    b = np.array([0.78, 0.79, 0.77, 0.80, 0.81])
    out1 = paired_bootstrap_delta_perfold(a, b, n_boot=500, seed=42)
    out2 = paired_bootstrap_delta_perfold(a, b, n_boot=500, seed=42)
    assert out1 == out2


@pytest.mark.math
def test_paired_bootstrap_zero_diff_ci_contains_zero() -> None:
    """If a ≡ b across folds, the delta CI must contain 0."""
    a = np.array([0.70, 0.72, 0.69])
    out = paired_bootstrap_delta_perfold(a, a, n_boot=500, seed=42)
    delta, lo, hi = out
    assert delta == 0.0
    assert lo == 0.0 and hi == 0.0


@pytest.mark.math
def test_paired_bootstrap_positive_diff_ci_excludes_zero() -> None:
    """Strong positive lift across all folds — CI should sit entirely > 0."""
    a = np.array([0.85, 0.87, 0.86, 0.88, 0.84])
    b = np.array([0.70, 0.72, 0.69, 0.73, 0.71])
    delta, lo, hi = paired_bootstrap_delta_perfold(a, b, n_boot=2000, seed=42)
    assert delta > 0
    assert lo > 0, f"Bootstrap CI {lo:.4f}..{hi:.4f} should exclude zero"


def test_paired_bootstrap_shape_mismatch_raises() -> None:
    with pytest.raises(ValueError, match="shape mismatch"):
        paired_bootstrap_delta_perfold(
            np.array([0.8, 0.9]),
            np.array([0.7]),
            n_boot=100,
        )


def test_paired_bootstrap_too_few_folds_raises() -> None:
    with pytest.raises(ValueError, match="at least 2"):
        paired_bootstrap_delta_perfold(np.array([0.8]), np.array([0.7]), n_boot=100)


def test_paired_bootstrap_invalid_confidence_level_raises() -> None:
    with pytest.raises(ValueError, match="confidence_level"):
        paired_bootstrap_delta_perfold(
            np.array([0.8, 0.9]),
            np.array([0.7, 0.8]),
            n_boot=100,
            confidence_level=1.5,
        )


# ----- Stratified bootstrap -----


@pytest.mark.math
def test_stratified_bootstrap_reproducible() -> None:
    rng = np.random.default_rng(0)
    n = 500
    y = rng.integers(0, 2, size=n)
    s = rng.uniform(size=n)
    strata = np.array(["A"] * (n // 2) + ["B"] * (n - n // 2))

    out1 = stratified_paired_bootstrap(y, s, strata, auprc, n_boot=500, seed=42)
    out2 = stratified_paired_bootstrap(y, s, strata, auprc, n_boot=500, seed=42)
    assert out1 == out2


@pytest.mark.math
def test_stratified_bootstrap_point_matches_full_metric() -> None:
    """Point estimate (no bootstrap) must equal the full-data metric."""
    rng = np.random.default_rng(1)
    n = 1000
    y = rng.integers(0, 2, size=n)
    s = rng.uniform(size=n)
    strata = np.array(["A"] * n)
    point, _, _ = stratified_paired_bootstrap(y, s, strata, auprc, n_boot=100, seed=42)
    assert point == pytest.approx(auprc(y, s), rel=1e-12)
