"""DFT preprocessing — non-negotiable order per `docs/v2_02 §3.2` and P3.

Order:
    1. Boundary exclusion  — mask first/last 50 bins (50 kb at 1 kb resolution).
    2. Mean subtraction    — x_n ← x_n − x̄  (so X_0 = 0 analytically).
    3. Hann window         — w_n = 0.5 · (1 − cos(2π n / (N−1))).
    4. DFT                 — X_k = Σ_n (w_n x_n) exp(−i 2π k n / N).

Skipping or reordering any step manufactures spurious high-frequency power
(P3 in `docs/v2_04 §1`). A reorder-detector test guards this in
`tests/test_dft_preprocess_order.py`.

Symbol audit (per §0.5):
- `x` is the binned signal in R^N.
- `N` is the DFT bin count (default 1000 = 1 Mb at 1 kb).
- Hann formula uses `N-1` in the denominator (standard convention,
  matches `numpy.hanning(N)`).
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]


def mask_boundary(x: FloatArray, n_bins: int = 50) -> FloatArray:
    """Zero out the first / last `n_bins` entries.

    Default `n_bins = 50` corresponds to 50 kb at the project's 1 kb bin
    resolution (`docs/v2_02 §3.2` step 1).

    Notes
    -----
    We zero rather than NaN because subsequent steps (mean subtraction,
    windowing) need a real-valued input. The zeros do not contribute
    spurious low-frequency energy after mean-subtraction (which is the next
    step) because they are subtracted along with the rest.

    Out-of-place: returns a new array; never mutates `x`.
    """
    if n_bins < 0:
        raise ValueError(f"n_bins must be non-negative, got {n_bins}")
    if 2 * n_bins >= len(x):
        raise ValueError(
            f"2 * n_bins ({2 * n_bins}) must be < len(x) ({len(x)}); "
            "boundary masking would zero the entire signal"
        )
    out = x.astype(np.float64, copy=True)
    if n_bins > 0:
        out[:n_bins] = 0.0
        out[-n_bins:] = 0.0
    return out


def mean_subtract(x: FloatArray) -> FloatArray:
    """Return `x − x.mean()`.

    After mean-subtraction the DC term `X_0` is analytically zero (the
    sum of a zero-mean sequence is zero), which is why the one-sided power
    spectrum sums over `k = 1, …, ⌊N/2⌋` and never over `k = 0`
    (`docs/v2_02 §3.3`).
    """
    x64 = x.astype(np.float64, copy=False)
    return x64 - x64.mean()


def hann_window(x: FloatArray) -> FloatArray:
    """Multiply by Hann window `w_n = 0.5 · (1 − cos(2π n / (N − 1)))`.

    Implementation note: `numpy.hanning(N)` matches this exact formula. We
    construct the window explicitly here so the formula is auditable next to
    the math comment, rather than hidden behind a library call.
    """
    n = len(x)
    if n < 2:
        # Degenerate; Hann of a 1-sample signal is undefined. Return as-is.
        return x.astype(np.float64, copy=True)
    indices = np.arange(n, dtype=np.float64)
    w = 0.5 * (1.0 - np.cos(2.0 * np.pi * indices / (n - 1.0)))
    return x.astype(np.float64, copy=False) * w


def preprocess_for_dft(x: FloatArray, boundary_bins: int = 50) -> FloatArray:
    """Apply `mask_boundary → mean_subtract → hann_window` in exactly this order.

    Reordering or skipping any step manufactures spurious high-frequency
    power (P3 in `docs/v2_04 §1`). The order is enforced here; downstream
    code should ALWAYS call this rather than the three primitives individually.
    """
    y = mask_boundary(x, n_bins=boundary_bins)
    y = mean_subtract(y)
    y = hann_window(y)
    return y
