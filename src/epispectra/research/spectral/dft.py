"""DFT primitives — `X_k`, one-sided `P_k`, frequency PMF `p_k`.

Authoritative formulas (`docs/v2_02 §3`):

    X_k = Σ_{n=0}^{N-1} (w_n · x_n) · exp(−i · 2π · k · n / N),    k = 0, …, N-1
    P_k = |X_k|² / N                                                k = 1, …, ⌊N/2⌋   (DC excluded)
    p_k = P_k / Σ_j P_j                                             Σ_k p_k = 1

Symbol audit:
- `N` = signal length = DFT bin count (default 1000 in M2; param-checked here).
- `X` is complex; `P_k = |X_k|² / N` is real and non-negative.
- The one-sided spectrum runs over `k = 1, …, ⌊N/2⌋`. For even `N` the
  Nyquist bin `k = N/2` IS included.

Edge case: when the input is constant (post-mean-subtract → all-zero), every
`P_k = 0` and the PMF is undefined. We return an all-NaN PMF rather than
0/0 = NaN with warnings, so downstream LightGBM can route via its native
missing-value handling.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64 | np.complex128]


def compute_dft(x: npt.ArrayLike) -> npt.NDArray[np.complex128]:
    """Return the complex N-length DFT of `x` via `numpy.fft.fft`.

    `numpy.fft.fft` uses the unnormalized convention `X_k = Σ x_n exp(−i 2π k n / N)`,
    which matches `docs/v2_02 §3.2 step 4`. We do NOT divide by N here; that
    normalization happens in `power_spectrum`.
    """
    return np.fft.fft(np.asarray(x, dtype=np.float64))


def power_spectrum(X: FloatArray, N: int) -> npt.NDArray[np.float64]:
    """One-sided power spectrum `P_k = |X_k|² / N` for `k = 1, …, ⌊N/2⌋`.

    The DC term `X_0` is excluded because after mean-subtraction it is
    analytically zero (`docs/v2_02 §3.2 step 2`).

    Returns
    -------
    np.ndarray
        Shape `(⌊N/2⌋,)`, dtype `float64`. Element `i` corresponds to
        frequency index `k = i + 1`.

    Raises
    ------
    ValueError
        If `N != len(X)`.
    """
    if len(X) != N:
        raise ValueError(f"power_spectrum: N={N} but len(X)={len(X)}")
    half = N // 2
    if half < 1:
        return np.zeros((0,), dtype=np.float64)
    # |X_k|² = X_k * conj(X_k). Use np.abs(X)**2 for numerical clarity.
    P_full = (np.abs(X) ** 2) / float(N)
    return P_full[1 : half + 1].astype(np.float64, copy=False)


def frequency_pmf(P: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Normalize the one-sided power spectrum to a probability mass function.

    Returns
    -------
    np.ndarray
        Length-equal-to-`P`. `p_k = P_k / Σ_j P_j`. If the total power is 0
        (constant input post-mean-subtract), returns an all-NaN array of the
        same shape — the caller's downstream features (`F_3`, `F_5`, `F_6`,
        `F_8`) must propagate the NaN per `docs/v2_02 §3.3 edge case`.
    """
    total = float(P.sum())
    if total <= 0.0 or not np.isfinite(total):
        return np.full_like(P, np.nan, dtype=np.float64)
    return (P / total).astype(np.float64, copy=False)
