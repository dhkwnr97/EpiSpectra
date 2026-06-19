"""Stats metrics — AUPRC, AUROC, ECE.

Every metric has an independent-reference cross-check (sklearn or hand-rolled).
"""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.metrics import (
    average_precision_score as sk_ap,
)
from sklearn.metrics import (
    roc_auc_score as sk_auc,
)

from epispectra.stats.metrics import (
    auprc,
    auroc,
    expected_calibration_error,
)


@pytest.fixture
def synthetic_binary() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    n = 500
    y_true = rng.integers(0, 2, size=n).astype(np.int64)
    # Predicted probability with mild signal: positives skew toward 1
    y_score = np.where(y_true == 1, rng.beta(5, 2, size=n), rng.beta(2, 5, size=n))
    return y_true, y_score


# ----- AUPRC -----


@pytest.mark.math
def test_auprc_matches_sklearn(synthetic_binary: tuple[np.ndarray, np.ndarray]) -> None:
    y, s = synthetic_binary
    assert auprc(y, s) == pytest.approx(float(sk_ap(y, s)), rel=1e-12)


@pytest.mark.math
def test_auprc_perfect_predictor_is_one() -> None:
    y = np.array([0, 1, 1, 0, 1])
    s = np.array([0.0, 1.0, 0.9, 0.1, 0.95])  # all positives ranked above negatives
    assert auprc(y, s) == 1.0


@pytest.mark.math
def test_auprc_random_predictor_near_prevalence() -> None:
    """Random scores → AP ≈ prevalence (positive-class fraction)."""
    rng = np.random.default_rng(2)
    n = 5000
    y = rng.integers(0, 2, size=n)
    s = rng.uniform(size=n)
    prevalence = float(y.mean())
    # Loose tolerance — random scores have variance
    assert auprc(y, s) == pytest.approx(prevalence, abs=0.05)


def test_auprc_single_class_returns_nan() -> None:
    y = np.zeros(5, dtype=int)
    s = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
    assert np.isnan(auprc(y, s))


# ----- AUROC -----


@pytest.mark.math
def test_auroc_matches_sklearn(synthetic_binary: tuple[np.ndarray, np.ndarray]) -> None:
    y, s = synthetic_binary
    assert auroc(y, s) == pytest.approx(float(sk_auc(y, s)), rel=1e-12)


@pytest.mark.math
def test_auroc_perfect_predictor_is_one() -> None:
    y = np.array([0, 1, 1, 0, 1])
    s = np.array([0.0, 1.0, 0.9, 0.1, 0.95])
    assert auroc(y, s) == 1.0


# ----- ECE -----


def _hand_rolled_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int) -> float:
    """Hand-rolled reference: bin → weighted-mean |acc - conf|."""
    edges = np.linspace(0, 1, n_bins + 1)
    n = len(y_true)
    ece = 0.0
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        if b == n_bins - 1:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        if mask.sum() == 0:
            continue
        acc = float(y_true[mask].mean())
        conf = float(y_prob[mask].mean())
        ece += (mask.sum() / n) * abs(acc - conf)
    return ece


@pytest.mark.math
def test_ece_matches_hand_rolled_reference() -> None:
    rng = np.random.default_rng(3)
    n = 1000
    y_true = rng.integers(0, 2, size=n)
    y_prob = rng.uniform(size=n)

    for n_bins in (5, 10, 15, 20):
        got = expected_calibration_error(y_true, y_prob, n_bins=n_bins)
        expected = _hand_rolled_ece(y_true, y_prob, n_bins=n_bins)
        assert got == pytest.approx(expected, rel=1e-12)


@pytest.mark.math
def test_ece_perfectly_calibrated_is_zero() -> None:
    """Construct samples where each bin's acc equals conf exactly."""
    # In each bin [k/10, (k+1)/10], place 100 samples with prob = (k + 0.5)/10
    # and arrange labels so empirical acc matches.
    rng = np.random.default_rng(0)
    y_true_parts: list[np.ndarray] = []
    y_prob_parts: list[np.ndarray] = []
    n_bins = 10
    for k in range(n_bins):
        n_in_bin = 1000
        conf = (k + 0.5) / n_bins
        # Sample labels Bernoulli(conf)
        labels = (rng.uniform(size=n_in_bin) < conf).astype(np.int64)
        # Probs all set to the actual fraction so acc == conf exactly
        actual_conf = float(labels.mean())
        probs = np.full(n_in_bin, actual_conf)
        y_true_parts.append(labels)
        y_prob_parts.append(probs)
    y_true = np.concatenate(y_true_parts)
    y_prob = np.concatenate(y_prob_parts)
    ece = expected_calibration_error(y_true, y_prob, n_bins=n_bins)
    assert ece == pytest.approx(0.0, abs=1e-12)


@pytest.mark.math
def test_ece_max_miscalibration_is_one() -> None:
    """Adversarial: prob=1 but always wrong, prob=0 but always right.
    Each yields |acc - conf| = 1 contribution; weighted by sample share."""
    y_true = np.array([0, 0, 0, 1, 1, 1])
    y_prob = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
    ece = expected_calibration_error(y_true, y_prob, n_bins=10)
    assert ece == pytest.approx(1.0, abs=1e-12)


def test_ece_empty_returns_nan() -> None:
    assert np.isnan(expected_calibration_error(np.array([]), np.array([])))
