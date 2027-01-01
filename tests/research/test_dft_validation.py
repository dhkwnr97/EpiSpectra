"""F_1 permutation test (P3) — synthetic positive and null cases."""

from __future__ import annotations

import numpy as np
import pytest

from epispectra.research.spectral.validation import permutation_test_f1


@pytest.mark.math
def test_permutation_rejects_constant_signal() -> None:
    """A list of constant signals has identical F_1 = 0 before and after shuffling.
    The test cannot reject the null and should DROP_F1."""
    signals = [np.full(256, 5.0) for _ in range(20)]
    result = permutation_test_f1(signals, n_permutations=20, boundary_bins=0)
    # All diffs are zero → wilcoxon p ≈ 1 → DROP_F1
    assert result.decision == "DROP_F1"


@pytest.mark.math
def test_permutation_detects_real_high_freq_content() -> None:
    """Signals with genuine high-frequency periodicity should have F_1 >> permuted F_1."""
    rng = np.random.default_rng(7)
    N = 512
    # Build signals with a strong high-frequency component (k_0 near N/2)
    n = np.arange(N)
    signals: list[np.ndarray] = []
    for i in range(15):
        k_0 = 180 + i  # well above k* = N/4 = 128
        x = 5.0 * np.sin(2 * np.pi * k_0 * n / N) + 0.5 * rng.standard_normal(N)
        signals.append(x)

    result = permutation_test_f1(
        signals,
        n_permutations=50,
        boundary_bins=0,
        p_threshold=0.05,
    )
    # Permutation destroys the periodicity → observed F_1 should be significantly larger
    assert result.decision == "PASS", (
        f"expected PASS, got DROP_F1; p_value={result.p_value}, "
        f"median_obs={result.median_observed_F1}, "
        f"median_perm={result.median_permuted_F1}"
    )
    assert result.median_observed_F1 > result.median_permuted_F1


def test_permutation_empty_signals_raises() -> None:
    with pytest.raises(ValueError, match="empty signals"):
        permutation_test_f1([], n_permutations=10)
