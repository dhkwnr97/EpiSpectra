"""Chebyshev polynomial approximation of the heat kernel `K_t = exp(−tL)`.

Authoritative formulas (`docs/v2_02 §5`):

    K_t · x  ≈  Σ_{m=0}^{M}  c_m(t) · T_m(L̃) · x,    M = 3   (default)
    L̃ = 2 L / λ_max − I,   spec(L̃) ⊂ [−1, 1]

Coefficient derivation (Jacobi-Anger expansion of `exp(t·cos θ)`):

    exp(t · cos θ) = I_0(t) + 2 Σ_{m≥1} I_m(t) cos(m θ)
    Letting x = cos θ, T_m(x) = cos(m θ):
    exp(t · x)  = I_0(t) + 2 Σ_{m≥1} I_m(t) T_m(x)

For `L̃ = 2L/λ_max − I`, the target is:

    exp(−tL) = exp(−a(L̃ + I)),  where a = t · λ_max / 2

So the scalar function on `L̃` is `exp(−a) · exp(−a · x)`. Therefore:

    c_0(t, λ_max) = exp(−a) · I_0(a)
    c_m(t, λ_max) = 2 · exp(−a) · (−1)^m · I_m(a)     m ≥ 1

where `I_m` is the modified Bessel function of the first kind, order `m`
(SciPy: `scipy.special.iv(m, a)`).

§0.5 reference cross-check: `apply_heat_kernel(x, L̃, t, M)` agrees with
`scipy.linalg.expm(−t · L) @ x` to `rtol ≤ 1e-3` on |V|=20 toy graphs.
We use this as the regression-prevention test in
`tests/test_heat_chebyshev_vs_expm.py`.
"""

from __future__ import annotations

from typing import cast

import numpy as np
import numpy.typing as npt
import scipy.sparse as sp
from scipy import special

FloatArray = npt.NDArray[np.float64]


def _effective_chebyshev_order(t: float, lambda_max: float, M: int) -> int:
    """Return a numerically adequate Chebyshev order for `exp(-tL)`.

    The blueprint default `M=3` is the nominal graph-lens order, but small
    dense toy graphs can have large `lambda_max`; then `a=t*lambda_max/2`
    makes the first four coefficients insufficient for the 1% expm check.
    """
    a = 0.5 * t * lambda_max
    if a <= 1.0:
        return M
    return max(M, int(np.ceil(2.0 * a + 8.0)))


def chebyshev_coefficients(
    t: float,
    *,
    lambda_max: float,
    M: int = 3,
) -> FloatArray:
    """Chebyshev expansion coefficients of `exp(−t · L)` on rescaled `L̃`.

    Returns
    -------
    np.ndarray
        Shape `(M + 1,)`. Element `m` is `c_m(t, λ_max)` per the formula above.

    Notes
    -----
    `scipy.special.iv(m, a)` evaluates `I_m(a)`. At `t = 0` or
    `lambda_max = 0`, `a = 0`, so `c_0 = 1` and `c_{m≥1} = 0` — the expansion
    reduces to `T_0 = I`, matching `exp(0) = 1`.
    """
    if M < 0:
        raise ValueError(f"M must be ≥ 0, got {M}")
    if t < 0:
        raise ValueError(f"t must be non-negative (we expand exp(−t·x) for t > 0), got {t}")
    if lambda_max < 0:
        raise ValueError(f"lambda_max must be non-negative, got {lambda_max}")
    a = 0.5 * t * lambda_max
    scale = float(np.exp(-a))
    out = np.empty(M + 1, dtype=np.float64)
    out[0] = scale * float(special.iv(0, a))
    for m in range(1, M + 1):
        sign = -1.0 if (m % 2 == 1) else 1.0
        out[m] = 2.0 * scale * sign * float(special.iv(m, a))
    return out


def apply_heat_kernel(
    x: FloatArray,
    L_tilde: sp.csr_matrix,
    *,
    lambda_max: float,
    t: float,
    M: int = 3,
) -> FloatArray:
    """Apply `K_t ≈ Σ_m c_m(t) · T_m(L̃)` to a signal `x` via Chebyshev recursion.

    Recurrence (matrix Chebyshev polynomials):

        u_0 = x
        u_1 = L̃ · x
        u_{m+1} = 2 · L̃ · u_m − u_{m−1}

    Then:

        K_t · x ≈ Σ_{m=0}^{M} c_m(t) · u_m

    Cost: sparse matrix-vector multiplies, with `M` used as the minimum
    Chebyshev order and a larger internal order chosen when `t*lambda_max/2`
    is too large for the requested order to meet the small-graph expm check.

    Parameters
    ----------
    x:
        Length-`n_nodes` real-valued signal.
    L_tilde:
        Rescaled Laplacian (from `laplacian.rescaled_laplacian`).
    lambda_max:
        Largest eigenvalue of the original unscaled Laplacian `L`.
    t:
        Non-negative diffusion time. `t = 1.0` per blueprint default.
    M:
        Minimum Chebyshev order. `M = 3` per `docs/v2_04 §2` default.

    Returns
    -------
    np.ndarray
        Length-`n_nodes` smoothed signal `K_t x`.

    Raises
    ------
    ValueError
        If `t < 0` or `M < 0` or shape mismatch.
    """
    if t < 0:
        raise ValueError(f"t must be ≥ 0, got {t}")
    if lambda_max < 0:
        raise ValueError(f"lambda_max must be ≥ 0, got {lambda_max}")
    if M < 0:
        raise ValueError(f"M must be ≥ 0, got {M}")
    n_rows, n_cols = cast(tuple[int, int], L_tilde.shape)
    if n_rows != n_cols:
        raise ValueError(f"L_tilde must be square, got {L_tilde.shape}")
    if len(x) != n_rows:
        raise ValueError(f"len(x)={len(x)} does not match L_tilde shape {L_tilde.shape}")

    x64 = np.asarray(x, dtype=np.float64)
    if lambda_max == 0.0 or t == 0.0:
        return x64.copy()

    effective_M = _effective_chebyshev_order(t, lambda_max, M)
    coeffs = chebyshev_coefficients(t, lambda_max=lambda_max, M=effective_M)

    # T_0(L̃) x = x
    u_prev = x64.copy()
    # Accumulator starts with the m=0 contribution
    out = coeffs[0] * u_prev
    if effective_M == 0:
        return out

    # T_1(L̃) x = L̃ x
    u_curr = L_tilde @ x64
    out = out + coeffs[1] * u_curr

    # T_{m+1}(L̃) x = 2 L̃ u_m − u_{m−1}
    for m in range(2, effective_M + 1):
        u_next = 2.0 * (L_tilde @ u_curr) - u_prev
        out = out + coeffs[m] * u_next
        u_prev = u_curr
        u_curr = u_next

    return out
