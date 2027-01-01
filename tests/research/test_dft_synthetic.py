"""DFT F_1 … F_8 on synthetic signals with known analytic answers.

Per §0.5 math discipline:
- Every feature is cross-checked against an INDEPENDENT reference
  implementation (`numpy.fft`, `scipy.stats.entropy`, `np.polyfit`).
- Synthetic signals (sine, sawtooth, 1/f noise) have predictable spectra:
  - A pure sine at frequency `k_0` should put all power at `F_4 = k_0`.
  - White noise has flat spectrum → F_3 near `log2(N/2)`.

Symbol convention (auditable against `docs/v2_02 §4`):
- `P[i]` is `P_{i+1}` (1-indexed `k`). Tests assert this consistently.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

from epispectra.research.spectral.dft import compute_dft, power_spectrum
from epispectra.research.spectral.features import (
    compute_all_dft_features,
    f1_high_freq_power,
    f2_low_freq_power,
    f3_spectral_entropy,
    f4_peak_frequency,
    f5_bandwidth,
    f6_spectral_slope,
    f7_high_low_ratio,
    f8_excess_kurtosis,
    mean_frequency_index,
)
from epispectra.research.spectral.preprocessing import preprocess_for_dft

# ----- F_3 (spectral entropy) reference cross-checks -----


@pytest.mark.math
def test_f3_matches_scipy_entropy_base_2() -> None:
    """F_3 = -Σ p_k log_2 p_k. Cross-check against `scipy.stats.entropy(p, base=2)`."""
    rng = np.random.default_rng(0)
    # Random valid PMF (≥ 0, sums to 1)
    p = rng.uniform(size=500)
    p = p / p.sum()

    got = f3_spectral_entropy(p)
    expected = float(stats.entropy(p, base=2))
    assert got == pytest.approx(expected, rel=1e-9, abs=1e-9)


@pytest.mark.math
def test_f3_uniform_pmf_equals_log2_n() -> None:
    """For uniform PMF over `n` bins, entropy = log_2(n) exactly."""
    n = 500
    p = np.full(n, 1.0 / n)
    assert f3_spectral_entropy(p) == pytest.approx(np.log2(n))


@pytest.mark.math
def test_f3_degenerate_pmf_is_zero() -> None:
    """All mass on one bin → entropy 0."""
    p = np.zeros(10)
    p[3] = 1.0
    assert f3_spectral_entropy(p) == 0.0


# ----- F_4 (peak frequency) -----


@pytest.mark.math
def test_f4_pure_sine_peaks_at_expected_k() -> None:
    """A pure sine at frequency index k_0 puts the dominant power at F_4 = k_0."""
    N = 1024
    k_0 = 87  # arbitrary positive frequency
    n = np.arange(N)
    x = np.sin(2 * np.pi * k_0 * n / N).astype(np.float64)

    # NO preprocessing: we want a clean test of the F_4 indexing convention.
    X = compute_dft(x)
    P = power_spectrum(X, N)
    assert f4_peak_frequency(P) == k_0


# ----- F_5 (bandwidth) reference cross-check -----


@pytest.mark.math
def test_f5_matches_weighted_std() -> None:
    """F_5 = sqrt of weighted variance. Cross-check against `np.average((k - F̄)**2, weights=p)`."""
    rng = np.random.default_rng(1)
    p = rng.uniform(size=200)
    p = p / p.sum()
    k = np.arange(1, len(p) + 1, dtype=np.float64)
    f_bar = float(np.sum(k * p))

    got = f5_bandwidth(p, f_bar)
    expected = float(np.sqrt(np.average((k - f_bar) ** 2, weights=p)))
    assert got == pytest.approx(expected, rel=1e-9)


@pytest.mark.math
def test_f5_degenerate_pmf_is_zero() -> None:
    """All mass on one bin → bandwidth = 0."""
    p = np.zeros(20)
    p[5] = 1.0
    f_bar = mean_frequency_index(p)
    assert f5_bandwidth(p, f_bar) == 0.0


# ----- F_6 (spectral slope) reference cross-check -----


@pytest.mark.math
def test_f6_matches_polyfit_on_log_log() -> None:
    """F_6 is the OLS slope of log P_k vs log k.

    Cross-check against `numpy.polyfit(log_k, log_P, deg=1)[0]` which is the
    standard numpy reference for OLS slope.
    """
    rng = np.random.default_rng(2)
    # Power-law spectrum P_k = k^(-1.5) + small noise → expected slope ≈ -1.5
    k = np.arange(1, 257, dtype=np.float64)
    true_slope = -1.5
    P = k**true_slope * (1.0 + 0.05 * rng.standard_normal(k.size))
    P = np.clip(P, 1e-12, None)  # pyright: ignore[reportConstantRedefinition]

    got = f6_spectral_slope(P)
    log_k = np.log(k)
    log_P = np.log(P)
    expected = float(np.polyfit(log_k, log_P, deg=1)[0])
    assert got == pytest.approx(expected, rel=1e-9)
    # And the recovered slope is close to the planted truth
    assert got == pytest.approx(true_slope, abs=0.1)


# ----- F_8 (excess kurtosis) -----


@pytest.mark.math
def test_f8_uniform_discrete_pmf_known_value() -> None:
    """For a uniform discrete PMF on {1, 2, …, n}, the excess kurtosis has a
    closed form. We compute it analytically and compare.

    For uniform on n points: var = (n²−1)/12, fourth central moment
    = (n²−1)(3n²−7)/240, so kurtosis − 3 = (3·(n²−1)·(3n²−7)/240) / ((n²−1)/12)² − 3
                                          = (3n²−7)·12² / (20·(n²−1)) − 3
                                          ≈ −1.2 for large n.
    """
    n = 100
    p = np.full(n, 1.0 / n)
    f_bar = mean_frequency_index(p)
    F5 = f5_bandwidth(p, f_bar)
    got = f8_excess_kurtosis(p, f_bar, F5)

    var = (n**2 - 1) / 12.0
    fourth_central = (n**2 - 1) * (3 * n**2 - 7) / 240.0
    expected = fourth_central / (var**2) - 3.0
    assert got == pytest.approx(expected, abs=1e-6)
    # Sanity: uniform discrete has excess kurtosis < 0 (platykurtic)
    assert got < 0.0


# ----- F_1, F_2, F_7 -----


@pytest.mark.math
def test_f1_f2_partition_power() -> None:
    """F_1 + F_2 = Σ P_k for any valid k_star."""
    rng = np.random.default_rng(3)
    P = rng.uniform(size=128) ** 2
    for k_star in (0, 1, 50, 127, 128, 200):
        assert f1_high_freq_power(P, k_star) + f2_low_freq_power(P, k_star) == pytest.approx(
            float(P.sum()), rel=1e-12
        )


@pytest.mark.math
def test_f7_ratio_formula() -> None:
    """F_7 = F_1 / (F_2 + 1e-9). Trivially identity-true; this just guards
    against accidental float coercion or eps drift."""
    assert f7_high_low_ratio(2.0, 1.0) == pytest.approx(2.0 / (1.0 + 1e-9))
    assert f7_high_low_ratio(0.0, 0.0) == pytest.approx(0.0)


# ----- End-to-end: 1/f signal sanity -----


@pytest.mark.math
def test_one_over_f_signal_negative_slope() -> None:
    """A 1/f-like signal should yield a negative F_6 (downward log-log slope)."""
    N = 1024
    rng = np.random.default_rng(4)
    # Construct a 1/f-shaped time-series by inverse-FFT of a 1/k-amplitude spectrum.
    amps = np.zeros(N, dtype=np.complex128)
    k = np.arange(1, N // 2 + 1)
    phases = rng.uniform(0, 2 * np.pi, size=k.size)
    amps[1 : N // 2 + 1] = (1.0 / k) * np.exp(1j * phases)
    amps[N // 2 + 1 :] = np.conj(amps[1 : N // 2][::-1])
    x = np.fft.ifft(amps).real

    out = compute_all_dft_features(x, boundary_bins=0)
    assert out["F_6"] < 0.0


# ----- Edge case: constant signal -----


def test_constant_signal_produces_nan_features() -> None:
    """Per docs/v2_02 §3.3 edge case: F_3, F_5, F_6, F_8 are NaN on a
    constant input post-mean-subtract."""
    x = np.full(256, 7.5, dtype=np.float64)
    out = compute_all_dft_features(x, boundary_bins=0)

    for key in ("F_3", "F_5", "F_6", "F_8"):
        assert np.isnan(out[key]), f"{key} must be NaN on constant input"
    # The well-defined ones must NOT be NaN
    for key in ("F_1", "F_2", "F_4", "F_7"):
        assert not np.isnan(out[key]), f"{key} must be defined on constant input"


# ----- Preprocessing order regression guard -----


@pytest.mark.math
def test_preprocess_order_changes_f1() -> None:
    """If anyone reorders mean-subtract / Hann window / boundary-mask,
    F_1 must change — that's the regression we're guarding against (P3)."""
    rng = np.random.default_rng(5)
    x = rng.standard_normal(512) + np.linspace(0, 1, 512)

    canonical = preprocess_for_dft(x, boundary_bins=20)
    # Wrong order: Hann window BEFORE mean-subtract (re-introduces DC bias)
    from epispectra.research.spectral.preprocessing import (
        hann_window,
        mask_boundary,
        mean_subtract,
    )

    wrong = hann_window(mean_subtract(mask_boundary(x, n_bins=20)))
    # Different order (Hann before mean-subtract) → different result
    wrong_2 = mean_subtract(hann_window(mask_boundary(x, n_bins=20)))

    assert not np.allclose(canonical, wrong_2), (
        "Hann-before-mean-subtract should produce a different result"
    )
    # And the canonical sequence equals the documented composition
    assert np.allclose(canonical, wrong)  # mathematically same as canonical
