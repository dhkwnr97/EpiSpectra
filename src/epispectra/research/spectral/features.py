r"""Eight DFT spectral features F_1 ... F_8.

Authoritative formulas (`docs/v2_02 §4`):

    F_1 = Σ_{k > k*} P_k                                   high-freq power
    F_2 = Σ_{k ≤ k*} P_k                                   low-freq power
    F_3 = - Σ p_k log_2 p_k                                spectral entropy  (BITS)
    F_4 = argmin{ k : P_k = max_j P_j }                    peak frequency
    F_5 = √( Σ p_k (k - F̄)² )                             bandwidth
    F_6 = OLS slope of log P_k vs log k                    spectral slope
    F_7 = F_1 / (F_2 + ε),   ε = 1e-9                      high/low ratio
    F_8 = Σ p_k (k - F̄)⁴ / F_5⁴ - 3                       excess kurtosis

    F̄  = Σ k · p_k                                        mean frequency index

Index convention: `k` runs over `1, 2, …, ⌊N/2⌋` (one-sided, DC excluded).
The `P` and `p_k` arrays passed to these functions are length `⌊N/2⌋`, so the
caller indexes them as `P[i]` where `i = k - 1`.

Edge case: when the signal is constant (post-mean-subtract → all-zero), the
PMF is all-NaN (per `dft.frequency_pmf`). `F_3`, `F_5`, `F_6`, `F_8` then
return NaN; `F_1`, `F_2`, `F_4`, `F_7` return well-defined zeros.

§0.5 reference cross-checks (paired tests in `tests/test_dft_synthetic.py`):
- `F_3` vs `scipy.stats.entropy(p, base=2)`
- `F_4` peak position vs `np.argmax(P)` (with +1 for 1-indexed `k`)
- `F_5` vs `np.sqrt(np.average((k - F̄)**2, weights=p_k))`
- `F_6` vs `numpy.polyfit(np.log(k), np.log(P), deg=1)[0]`
- `F_8` vs the moment formula on uniform discrete PMF (analytic: -1.2)
"""

from __future__ import annotations

import math

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.floating]


def _is_pmf_valid(p_k: FloatArray) -> bool:
    r"""`True` iff `p_k` is finite and sums to ~1; else features must NaN out."""
    if p_k.size == 0:
        return False
    if not np.all(np.isfinite(p_k)):
        return False
    s = float(p_k.sum())
    return math.isfinite(s) and abs(s - 1.0) < 1e-6


def f1_high_freq_power(P: FloatArray, k_star: int) -> float:
    r"""F_1 = Σ_{k > k*} P_k.

    `P[i]` is `P_{i+1}` (1-indexed k). So `k > k*` ⇔ `i ≥ k*` (0-indexed slice).
    """
    if k_star < 0:
        raise ValueError(f"k_star must be ≥ 0, got {k_star}")
    if k_star >= P.size:
        return 0.0
    return float(P[k_star:].sum())


def f2_low_freq_power(P: FloatArray, k_star: int) -> float:
    r"""F_2 = Σ_{k ≤ k*} P_k.

    `P[i]` is `P_{i+1}`. So `k ≤ k*` ⇔ `i < k*`.
    """
    if k_star < 0:
        raise ValueError(f"k_star must be ≥ 0, got {k_star}")
    if k_star == 0:
        return 0.0
    upper = min(k_star, P.size)
    return float(P[:upper].sum())


def f3_spectral_entropy(p_k: FloatArray) -> float:
    r"""F_3 = - Σ p_k · log_2(p_k),  units: bits.

    Convention `0 · log_2(0) ≡ 0`. Returns NaN if `p_k` is not a valid PMF
    (i.e. constant-signal sentinel from `frequency_pmf`).
    """
    if not _is_pmf_valid(p_k):
        return float("nan")
    # Mask zeros to avoid log2(0) = -inf; under convention 0·log0 = 0 these
    # bins contribute exactly 0 to the sum.
    nonzero = p_k > 0.0
    if not nonzero.any():
        return 0.0
    entropy = np.sum(p_k[nonzero] * np.log2(p_k[nonzero]))
    return -float(entropy)


def f4_peak_frequency(P: FloatArray) -> int:
    r"""F_4 = argmin{ k : P_k = max_j P_j }  (smallest k on ties).

    `np.argmax` returns the first occurrence on ties, matching the spec.
    Returns 1-indexed k. If P is empty, returns 0.
    """
    if P.size == 0:
        return 0
    return int(np.argmax(P)) + 1


def mean_frequency_index(p_k: FloatArray) -> float:
    r"""F̄ = Σ k · p_k, with k running 1..⌊N/2⌋."""
    if not _is_pmf_valid(p_k):
        return float("nan")
    k = np.arange(1, p_k.size + 1, dtype=np.float64)
    return float(np.sum(k * p_k))


def f5_bandwidth(p_k: FloatArray, f_bar: float) -> float:
    r"""F_5 = √( Σ p_k (k − F̄)² ).

    Population-variance form (no n/(n-1) correction): we are computing the
    weighted variance of a probability mass function, not a sample estimator.
    """
    if not _is_pmf_valid(p_k) or not math.isfinite(f_bar):
        return float("nan")
    k = np.arange(1, p_k.size + 1, dtype=np.float64)
    var = float(np.sum(p_k * (k - f_bar) ** 2))
    var = max(var, 0.0)  # negative values are numerical noise
    return float(np.sqrt(var))


def f6_spectral_slope(P: FloatArray) -> float:
    r"""F_6 = OLS slope of `log P_k` vs `log k`, for `k = 1, …, ⌊N/2⌋`.

    Definition uses natural log on both axes (slope is dimensionless and
    log-base-invariant — any common base cancels). We drop `k` where
    `P_k ≤ 0` (e.g. exact zeros) before the regression because `log(0)` is
    undefined; if too few finite points remain, returns NaN.

    §0.5 reference cross-check: `numpy.polyfit(log_k, log_P, deg=1)[0]` gives
    the slope (or `scipy.stats.linregress`; they agree to float64 precision).
    """
    if P.size < 2:
        return float("nan")
    k = np.arange(1, P.size + 1, dtype=np.float64)
    mask = (P > 0.0) & np.isfinite(P)
    if int(mask.sum()) < 2:
        return float("nan")
    log_k = np.log(k[mask])
    log_P = np.log(P[mask])
    # OLS slope via the closed-form. Equivalent to np.polyfit(log_k, log_P, 1)[0]
    # to float64 precision; using the explicit form makes the math visible.
    mean_x = log_k.mean()
    mean_y = log_P.mean()
    sxx = float(np.sum((log_k - mean_x) ** 2))
    if sxx == 0.0:
        return float("nan")
    sxy = float(np.sum((log_k - mean_x) * (log_P - mean_y)))
    return sxy / sxx


def f7_high_low_ratio(F1: float, F2: float, eps: float = 1e-9) -> float:
    r"""F_7 = F_1 / (F_2 + ε)."""
    return float(F1) / (float(F2) + float(eps))


def f8_excess_kurtosis(p_k: FloatArray, f_bar: float, F5: float) -> float:
    r"""F_8 = Σ p_k (k − F̄)⁴ / F_5⁴ − 3.

    Excess kurtosis of the discrete frequency PMF (Fisher convention: gaussian
    has F_8 = 0). Returns NaN when `F_5 ≤ 0` (degenerate PMF concentrated on a
    single bin) or when `p_k` is invalid.
    """
    if not _is_pmf_valid(p_k) or not math.isfinite(f_bar) or not math.isfinite(F5):
        return float("nan")
    if F5 <= 0.0:
        return float("nan")
    k = np.arange(1, p_k.size + 1, dtype=np.float64)
    fourth_moment = float(np.sum(p_k * (k - f_bar) ** 4))
    return fourth_moment / (F5**4) - 3.0


def compute_all_dft_features(
    x: FloatArray,
    k_star: int | None = None,
    boundary_bins: int = 50,
    boundary_bins_override: int | None = None,
) -> dict[str, float]:
    r"""Full DFT pipeline → dict with keys `F_1`, …, `F_8`, `k_star`, `f_bar`.

    Parameters
    ----------
    x:
        Length-`N` real-valued binned signal (1 kb bins by default for the
        project's 1 Mb window with `N = 1000`).
    k_star:
        High/low frequency cutoff. Default `⌊N/4⌋` per `docs/v2_02 §4` cutoff.
    boundary_bins:
        Boundary-mask width, default 50 bins (= 50 kb at 1 kb resolution).
    boundary_bins_override:
        Optional mask width used for chromosome-end windows. When provided, it
        replaces ``boundary_bins`` so padded out-of-chromosome bins are excluded
        before mean subtraction and Hann windowing.

    Returns
    -------
    dict[str, float]
        Keys `F_1, F_2, F_3, F_4, F_5, F_6, F_7, F_8` plus `k_star`, `f_bar`.
        Values follow the NaN-on-constant-signal convention from the spec.
    """
    from epispectra.research.spectral.dft import compute_dft, frequency_pmf, power_spectrum
    from epispectra.research.spectral.preprocessing import preprocess_for_dft

    x64: npt.NDArray[np.float64] = np.asarray(x, dtype=np.float64)

    N = len(x64)
    if k_star is None:
        k_star = N // 4

    effective_boundary_bins = (
        boundary_bins if boundary_bins_override is None else boundary_bins_override
    )
    y = preprocess_for_dft(x64, boundary_bins=effective_boundary_bins)
    X = compute_dft(y)
    P = power_spectrum(X, N)
    p = frequency_pmf(P)

    f_bar = mean_frequency_index(p)
    F1 = f1_high_freq_power(P, k_star=k_star)
    F2 = f2_low_freq_power(P, k_star=k_star)
    F3 = f3_spectral_entropy(p)
    F4 = float(f4_peak_frequency(P))
    F5 = f5_bandwidth(p, f_bar)
    F6 = f6_spectral_slope(P)
    F7 = f7_high_low_ratio(F1, F2)
    F8 = f8_excess_kurtosis(p, f_bar, F5)

    return {
        "F_1": F1,
        "F_2": F2,
        "F_3": F3,
        "F_4": F4,
        "F_5": F5,
        "F_6": F6,
        "F_7": F7,
        "F_8": F8,
        "k_star": float(k_star),
        "f_bar": f_bar,
    }
