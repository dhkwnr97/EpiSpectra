"""Paired ΔAUPRC contrasts + Bonferroni correction.

Cross-checks:
- `bonferroni_correct` matches `statsmodels.stats.multitest.multipletests(method="bonferroni")[1]`.
- Paired ΔAUPRC sign convention: positive `delta_mean` ↔ A0 beats A_k.
- Contrast-table acceptance decisions follow docs/v2_06 §6.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from epispectra.ablation.compare import (
    acceptance_decision,
    bonferroni_correct,
    build_contrast_table,
    paired_delta_auprc,
)
from epispectra.ablation.runner import AblationResult, FoldOutcome


def _fake_result(config_id: str, auprcs: list[float]) -> AblationResult:
    outcomes = tuple(
        FoldOutcome(
            fold=i,
            auprc=v,
            auroc=0.5,
            ece_before_cp=0.0,
            per_tissue_coverage_pass_fraction=1.0,
            n_train=100,
            n_val=20,
            elapsed_s=0.1,
        )
        for i, v in enumerate(auprcs)
    )
    return AblationResult(config_id=config_id, fold_outcomes=outcomes)


# ----- Bonferroni -----


@pytest.mark.math
def test_bonferroni_matches_statsmodels() -> None:
    """Paired reference per docs/known_caveats.md §M4.x."""
    pytest.importorskip("statsmodels")
    from statsmodels.stats.multitest import multipletests

    rng = np.random.default_rng(0)
    p = rng.uniform(size=10).astype(np.float64)

    ours = bonferroni_correct(p)
    _, ref_corr, _, _ = multipletests(p, method="bonferroni")
    np.testing.assert_allclose(ours, ref_corr, rtol=1e-12, atol=1e-12)


@pytest.mark.math
def test_bonferroni_clipped_at_one() -> None:
    """Bonferroni-corrected p-values must be clipped at 1.0."""
    p = np.array([0.5, 0.6, 0.7])
    out = bonferroni_correct(p, n_contrasts=5)
    np.testing.assert_array_equal(out, [1.0, 1.0, 1.0])


@pytest.mark.math
def test_bonferroni_at_significance_boundary() -> None:
    """A raw p=0.01 with n=5 → 0.05 (boundary)."""
    p = np.array([0.01])
    out = bonferroni_correct(p, n_contrasts=5)
    assert out[0] == pytest.approx(0.05, rel=1e-12)


def test_bonferroni_rejects_out_of_range_pvalues() -> None:
    with pytest.raises(ValueError, match="lie in"):
        bonferroni_correct(np.array([-0.1, 0.5]))
    with pytest.raises(ValueError, match="lie in"):
        bonferroni_correct(np.array([0.5, 1.5]))


def test_bonferroni_rejects_bad_shape() -> None:
    with pytest.raises(ValueError, match="1-D"):
        bonferroni_correct(np.array([[0.1, 0.2]]))


# ----- Paired ΔAUPRC -----


@pytest.mark.math
def test_paired_delta_auprc_sign_convention() -> None:
    """delta = mean(A0 − A_k); positive → A0 beats A_k."""
    a0 = _fake_result("A0", [0.80, 0.82, 0.79, 0.81, 0.83])
    a2 = _fake_result("A2", [0.70, 0.72, 0.69, 0.71, 0.73])  # uniformly worse
    delta, lo, hi, p = paired_delta_auprc(a0, a2, n_boot=500, seed=42)
    assert delta > 0, "A0 should beat A2 → positive delta"
    assert lo > 0, "CI should exclude zero on a uniform lift"


@pytest.mark.math
def test_paired_delta_auprc_no_effect_ci_contains_zero() -> None:
    """If A0 == A_k everywhere, delta = 0 and CI = [0, 0]."""
    a0 = _fake_result("A0", [0.80, 0.82, 0.79, 0.81, 0.83])
    a_eq = _fake_result("Aeq", a0.fold_auprc.tolist())
    delta, lo, hi, p = paired_delta_auprc(a0, a_eq, n_boot=500, seed=42)
    assert delta == 0.0
    assert lo == 0.0 and hi == 0.0


@pytest.mark.math
def test_paired_delta_auprc_one_sided_p_value_smoothed() -> None:
    """p-value uses add-one smoothing so it never returns 0 exactly."""
    a0 = _fake_result("A0", [0.95] * 5)
    a_low = _fake_result("Alow", [0.10] * 5)
    _delta, _lo, _hi, p = paired_delta_auprc(a0, a_low, n_boot=100, seed=42)
    assert p == pytest.approx(1.0 / 101.0, abs=1e-9)


# ----- build_contrast_table -----


@pytest.mark.math
def test_build_contrast_table_columns() -> None:
    results = {
        "A0": _fake_result("A0", [0.85, 0.87, 0.86, 0.88, 0.84]),
        "A1": _fake_result(
            "A1", [0.85, 0.87, 0.86, 0.88, 0.84]
        ),  # A1 has same point AUPRC; UQ contribution is via coverage
        "A2": _fake_result("A2", [0.70, 0.72, 0.69, 0.73, 0.71]),  # uniformly worse
        "A3": _fake_result("A3", [0.78, 0.79, 0.78, 0.80, 0.77]),  # smaller hit
        "A4": _fake_result("A4", [0.84, 0.86, 0.85, 0.87, 0.83]),  # tiny hit
    }
    df = build_contrast_table(results, n_boot=300, seed=42)
    assert set(df.columns) == {
        "contrast",
        "config_id",
        "delta_mean",
        "ci_low_95",
        "ci_high_95",
        "p_value_one_sided",
        "p_value_bonferroni",
        "n_folds",
    }
    # Every contrast present
    assert sorted(df["config_id"].to_list()) == ["A1", "A2", "A3", "A4"]


@pytest.mark.math
def test_build_contrast_table_skips_errored_configs() -> None:
    """Configs with error are emitted as NaN rows; Bonferroni runs over survivors."""
    results = {
        "A0": _fake_result("A0", [0.85, 0.87, 0.86, 0.88, 0.84]),
        "A2": _fake_result("A2", [0.70, 0.72, 0.69, 0.73, 0.71]),
        "A3": AblationResult(config_id="A3", fold_outcomes=(), error="boom"),
    }
    df = build_contrast_table(results, n_boot=300, seed=42)
    a3_row = df.filter(pl.col("config_id") == "A3").row(0, named=True)
    assert a3_row["delta_mean"] != a3_row["delta_mean"]  # NaN
    a2_row = df.filter(pl.col("config_id") == "A2").row(0, named=True)
    assert not (a2_row["delta_mean"] != a2_row["delta_mean"])  # Not NaN
    # Bonferroni n_contrasts = 1 (only A2 survived)
    # So A2's corrected p == its raw p
    assert a2_row["p_value_bonferroni"] == pytest.approx(
        a2_row["p_value_one_sided"],
        rel=1e-9,
    )


def test_build_contrast_table_requires_a0() -> None:
    with pytest.raises(KeyError, match="A0"):
        build_contrast_table({"A2": _fake_result("A2", [0.7])}, n_boot=100, seed=42)


# ----- acceptance_decision -----


@pytest.mark.math
def test_acceptance_decision_pass_when_significant_and_large_effect() -> None:
    df = pl.DataFrame(
        {
            "contrast": ["A0 vs A2"],
            "config_id": ["A2"],
            "delta_mean": [0.05],
            "ci_low_95": [0.04],
            "ci_high_95": [0.06],
            "p_value_one_sided": [0.001],
            "p_value_bonferroni": [0.005],
            "n_folds": [5],
        }
    )
    d = acceptance_decision(df)
    assert d["A2"] == "PASS (lens contributes)"


def test_acceptance_decision_reframe_when_small_but_significant() -> None:
    df = pl.DataFrame(
        {
            "contrast": ["A0 vs A2"],
            "config_id": ["A2"],
            "delta_mean": [0.005],  # < 1 pp
            "ci_low_95": [0.001],
            "ci_high_95": [0.008],
            "p_value_one_sided": [0.001],
            "p_value_bonferroni": [0.005],
            "n_folds": [5],
        }
    )
    d = acceptance_decision(df)
    assert "REFRAME" in d["A2"]


def test_acceptance_decision_fail_when_not_significant() -> None:
    df = pl.DataFrame(
        {
            "contrast": ["A0 vs A2"],
            "config_id": ["A2"],
            "delta_mean": [0.05],
            "ci_low_95": [-0.01],
            "ci_high_95": [0.10],
            "p_value_one_sided": [0.30],
            "p_value_bonferroni": [1.0],
            "n_folds": [5],
        }
    )
    d = acceptance_decision(df)
    assert "FAIL TO REJECT" in d["A2"]
