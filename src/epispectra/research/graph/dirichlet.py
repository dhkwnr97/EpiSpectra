r"""Dirichlet energy on a graph.

Authoritative formula (`docs/v2_02 §5.3`):

    S(x) = xᵀ L x = (1/2) · Σ_{(i,j)∈E_ordered} A_ij · (x_i - x_j)²
                  = Σ_{(i,j)∈E_undirected} A_ij · (x_i - x_j)²

Both equalities are mathematically equivalent; which gives the (1/2) prefactor
depends on whether `E` enumerates ordered or unordered edges. We compute
`S(x)` directly via the quadratic form `xᵀ L x` (no ambiguity), and the test
verifies the alternative edge-sum forms agree to float64 precision.

Properties (exercised in `tests/test_dirichlet_relabel_invariance.py`):

- **Non-negativity**: `S(x) ≥ 0` for all real `x` (because `L` is PSD).
- **Relabel invariance**: `S` is invariant under any consistent permutation
  of the node order on `L`.
- **Zero on constants**: `S(c · 1) = 0` for any scalar `c` (because `L · 1 = 0`).
"""

from __future__ import annotations

from typing import cast

import numpy as np
import numpy.typing as npt
import scipy.sparse as sp

FloatArray = npt.NDArray[np.float64]


def dirichlet_energy(x: FloatArray, L: sp.csr_matrix) -> float:
    r"""Return `S(x) = xᵀ L x`.

    Parameters
    ----------
    x:
        Length-`n_nodes` real-valued signal.
    L:
        Sparse symmetric PSD Laplacian (from `combinatorial_laplacian`).

    Returns
    -------
    float
        `xᵀ L x`. By PSD-ness, ≥ 0. Values within float64 rounding noise of
        zero (either sign, relative to the size of `x`) are returned as 0.0.

    Notes
    -----
    For huge graphs, computing `Lx` then `xᵀ(Lx)` is `O(|E|)`, far cheaper
    than forming the dense `xᵀLx` product. We use this two-step form.
    """
    n_rows, n_cols = cast(tuple[int, int], L.shape)
    if n_rows != n_cols:
        raise ValueError(f"L must be square, got {L.shape}")
    if len(x) != n_rows:
        raise ValueError(f"len(x)={len(x)} does not match L shape {L.shape}")

    x64 = np.asarray(x, dtype=np.float64)
    # S(x) = xᵀ L x  via one SpMV (L @ x) then a dot product — O(nnz(L)),
    # and crucially NO `L.tocoo()`.  The previous edge-sum form rebuilt three
    # ~58M-element COO arrays (~1.4 GB) on EVERY call; under the 28,920-variant
    # loop that allocation churn was the dominant graph cost.  This is the
    # two-step form already promised in the docstring, mathematically identical
    # to xᵀLx up to float64 associativity.
    Lx = L @ x64
    s = float(x64 @ Lx)
    # Rounding noise grows with the magnitude of x. For a combinatorial
    # Laplacian |x|ᵀ|L||x| ≤ 2·Σ Lᵢᵢxᵢ², which gives the scale of that noise.
    scale = 2.0 * float(np.abs(L.diagonal()) @ (x64 * x64))
    if abs(s) <= 16.0 * np.finfo(np.float64).eps * scale:
        return 0.0
    return s
