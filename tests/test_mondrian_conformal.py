"""Mondrian conformal classifier — finite-sample quantile + coverage guarantee.

Per §0.5 math discipline:
- Quantile formula tested vs explicit order-statistic computation.
- Coverage simulation: on synthetic data, empirical coverage ≥ 1 − α in
  expectation (validated over 100 random trials).
- Min-group-size guard raises when violated.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from scipy import stats

from epispectra.conformal.coverage import (
    coverage_audit,
    empirical_coverage_per_group,
    fraction_groups_passing,
)
from epispectra.conformal.mondrian import (
    MondrianConformalClassifier,
    _mondrian_quantile_finite_sample,
)
from epispectra.conformal.scores import nonconformity_score_classification

# ----- Non-conformity score -----


@pytest.mark.math
def test_nonconformity_score_formula() -> None:
    """s_i = 1 − f̂(X_i)[Y_i]."""
    probs = np.array([[0.9, 0.1], [0.2, 0.8], [0.5, 0.5]])
    y = np.array([0, 1, 1])
    scores = nonconformity_score_classification(probs, y)
    np.testing.assert_allclose(scores, [0.1, 0.2, 0.5], rtol=1e-12)


@pytest.mark.math
def test_nonconformity_score_perfect_confidence_zero() -> None:
    probs = np.array([[1.0, 0.0], [0.0, 1.0]])
    y = np.array([0, 1])
    np.testing.assert_array_equal(nonconformity_score_classification(probs, y), [0.0, 0.0])


def test_nonconformity_rejects_bad_label() -> None:
    probs = np.array([[0.5, 0.5]])
    with pytest.raises(ValueError, match="outside"):
        nonconformity_score_classification(probs, np.array([2]))


# ----- Mondrian quantile -----


@pytest.mark.math
def test_quantile_finite_sample_formula() -> None:
    """k = ceil((n+1)(1-α)) per Vovk; verify against explicit order statistic."""
    rng = np.random.default_rng(0)
    scores = rng.uniform(size=20).astype(np.float64)
    alpha = 0.10
    n = 20
    expected_k = int(math.ceil((n + 1) * (1.0 - alpha)))
    expected = float(np.sort(scores)[expected_k - 1])

    got = _mondrian_quantile_finite_sample(scores, alpha)
    assert got == pytest.approx(expected, rel=1e-12)


@pytest.mark.math
def test_quantile_alpha_zero_yields_max() -> None:
    """At α → 0, the quantile should equal the maximum score (cover everything)."""
    scores = np.array([0.1, 0.3, 0.5, 0.2, 0.8])
    got = _mondrian_quantile_finite_sample(scores, alpha=1e-6)
    assert got == 0.8


def test_quantile_empty_returns_inf() -> None:
    assert _mondrian_quantile_finite_sample(np.array([]), alpha=0.1) == float("inf")


def test_quantile_rejects_bad_alpha() -> None:
    with pytest.raises(ValueError):
        _mondrian_quantile_finite_sample(np.array([0.1]), alpha=0.0)
    with pytest.raises(ValueError):
        _mondrian_quantile_finite_sample(np.array([0.1]), alpha=1.0)


# ----- MondrianConformalClassifier fit / predict -----


def _make_calibration_data(
    n_per_group: int = 500,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Synthetic 2-class binary problem with 3 tissue groups."""
    rng = np.random.default_rng(seed)
    n_total = n_per_group * 3
    # True labels uniformly 0/1
    y = rng.integers(0, 2, size=n_total)
    # Predicted probs: well-calibrated for class 1
    probs = np.column_stack(
        [
            rng.beta(2, 5, size=n_total),  # p0 placeholder
            rng.beta(2, 5, size=n_total),  # p1
        ]
    )
    # Normalize
    probs = probs / probs.sum(axis=1, keepdims=True)
    groups = np.array(["A"] * n_per_group + ["B"] * n_per_group + ["C"] * n_per_group)
    return probs, y, groups


def test_mondrian_fit_min_group_size_guard() -> None:
    """fit() must raise if any tissue has < n_cal_min samples (P1 requirement)."""
    probs, y, groups = _make_calibration_data(n_per_group=50)  # under 200 default
    clf = MondrianConformalClassifier(alpha=0.10, n_cal_min=200)
    with pytest.raises(ValueError, match="n_cal_min"):
        clf.fit(probs, y, groups)


def test_mondrian_fit_succeeds_above_min() -> None:
    probs, y, groups = _make_calibration_data(n_per_group=300)
    clf = MondrianConformalClassifier(alpha=0.10, n_cal_min=200)
    clf.fit(probs, y, groups)
    assert clf.is_fit
    assert set(clf.quantiles_.keys()) == {"A", "B", "C"}
    assert clf.n_classes_ == 2


def test_mondrian_predict_before_fit_raises() -> None:
    clf = MondrianConformalClassifier()
    with pytest.raises(RuntimeError, match="before fit"):
        clf.predict_set(np.array([[0.5, 0.5]]), np.array(["A"]))


def test_mondrian_predict_unseen_group_raises() -> None:
    probs, y, groups = _make_calibration_data(n_per_group=300)
    clf = MondrianConformalClassifier(alpha=0.10, n_cal_min=200).fit(probs, y, groups)
    with pytest.raises(KeyError, match="unseen at fit time"):
        clf.predict_set(np.array([[0.5, 0.5]]), np.array(["Z"]))


def test_mondrian_save_load_roundtrip(tmp_path: Path) -> None:
    probs, y, groups = _make_calibration_data(n_per_group=300)
    clf = MondrianConformalClassifier(alpha=0.10, n_cal_min=200).fit(probs, y, groups)

    p = tmp_path / "mondrian.json"
    clf.save(p)
    clf2 = MondrianConformalClassifier.load(p)
    assert clf2.alpha == clf.alpha
    assert clf2.quantiles_ == clf.quantiles_

    # Predict identically
    test_probs = np.array([[0.3, 0.7], [0.9, 0.1]])
    test_groups = np.array(["A", "B"])
    assert clf.predict_set(test_probs, test_groups) == clf2.predict_set(test_probs, test_groups)


# ----- Coverage guarantee (the headline test) -----


@pytest.mark.math
@pytest.mark.slow
def test_marginal_coverage_holds_on_average() -> None:
    """Under exchangeability, empirical coverage on a fresh holdout should be
    `≥ 1 − α` in expectation. We simulate 100 independent (cal, test) splits
    and check the average coverage clears `1 − α − 2/√n_test_cal`.

    Setup: simple well-calibrated 2-class problem; we know α=0.10 so
    target = 0.90; expect average ≥ 0.90 − a small slack.
    """
    rng = np.random.default_rng(42)
    n_cal = 500
    n_test = 200
    alpha = 0.10
    coverages: list[float] = []

    for _ in range(100):
        # Calibration data
        y_cal = rng.integers(0, 2, size=n_cal)
        # Generate p1 such that the (p1, y) pair is exchangeable
        true_p1 = rng.beta(2, 2, size=n_cal)
        # Sample y_cal | p1 to get exchangeability
        y_cal = (rng.uniform(size=n_cal) < true_p1).astype(np.int64)
        probs_cal = np.column_stack([1 - true_p1, true_p1])
        groups_cal = np.array(["A"] * n_cal)

        # Test data — same DGP, exchangeable
        true_p1_test = rng.beta(2, 2, size=n_test)
        y_test = (rng.uniform(size=n_test) < true_p1_test).astype(np.int64)
        probs_test = np.column_stack([1 - true_p1_test, true_p1_test])
        groups_test = np.array(["A"] * n_test)

        clf = MondrianConformalClassifier(alpha=alpha, n_cal_min=10).fit(
            probs_cal,
            y_cal,
            groups_cal,
        )
        sets = clf.predict_set(probs_test, groups_test)
        covered = sum(int(y_test[i]) in sets[i] for i in range(n_test))
        coverages.append(covered / n_test)

    mean_coverage = float(np.mean(coverages))
    # 2-sigma slack on a Bernoulli mean of size 100 trials × n_test=200
    se = math.sqrt(0.9 * 0.1 / (100 * n_test))
    assert mean_coverage >= 1.0 - alpha - 3.0 * se, (
        f"mean coverage {mean_coverage:.4f} below 1-α={1 - alpha:.4f} target "
        f"(slack 3·SE={3 * se:.4f})"
    )


# ----- Coverage audit -----


def test_coverage_audit_threshold() -> None:
    df = pl.DataFrame(
        {
            "tissue": ["A", "B", "C"],
            "n_test": [100, 100, 100],
            "n_covered": [90, 80, 76],  # 0.90, 0.80, 0.76
            "coverage": [0.90, 0.80, 0.76],
            "coverage_ci_low_95": [0.85, 0.75, 0.70],
            "coverage_ci_high_95": [0.94, 0.85, 0.81],
        }
    )
    audit = coverage_audit(df, alpha=0.10, floor_factor=0.85)
    # floor = 0.85 * 0.90 = 0.765
    assert audit["A"] is True
    assert audit["B"] is True
    assert audit["C"] is False  # 0.76 < 0.765? Actually 0.76 < 0.765 → False
    assert fraction_groups_passing(audit) == pytest.approx(2.0 / 3.0)


def test_empirical_coverage_per_group_simple() -> None:
    """Manual count: 5 samples per group, 4 covered ⇒ 0.8."""
    y_true = np.array([0, 1, 0, 1, 0, 1, 0, 1, 0, 1])
    pred_sets: list[set[int]] = [
        {0, 1},
        {1},
        {0},
        {0},
        {0},  # group A: covered = [T, T, T, F, T] = 4/5
        {1},
        {0, 1},
        {1},
        {0, 1},
        {0, 1},  # group B: covered = [T, T, T, T, T] = 5/5
    ]
    groups = np.array(["A"] * 5 + ["B"] * 5)
    df = empirical_coverage_per_group(y_true, pred_sets, groups)
    assert df.filter(pl.col("tissue") == "A")["n_covered"][0] == 4
    assert df.filter(pl.col("tissue") == "B")["n_covered"][0] == 5


def test_empirical_coverage_ci_via_clopper_pearson() -> None:
    """Independent reference: scipy.stats.binomtest.proportion_ci."""
    y_true = np.array([1, 1, 1, 1, 0])
    sets: list[set[int]] = [{1}, {1}, {1}, {1}, {1}]  # 4/5 covered
    groups = np.array(["A"] * 5)
    df = empirical_coverage_per_group(y_true, sets, groups)

    expected_ci = stats.binomtest(k=4, n=5).proportion_ci(
        confidence_level=0.95,
        method="exact",
    )
    assert df["coverage_ci_low_95"][0] == pytest.approx(expected_ci.low, rel=1e-9)
    assert df["coverage_ci_high_95"][0] == pytest.approx(expected_ci.high, rel=1e-9)
