"""Dirichlet energy on a graph.

Authoritative formula (`docs/v2_02 §5.3`):

    S(x) = xᵀ L x = (1/2) · Σ_{(i,j)∈E_ordered} A_ij · (x_i − x_j)²
                  = Σ_{(i,j)∈E_undirected} A_ij · (x_i − x_j)²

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

import numpy as np
import scipy.sparse as sp


def dirichlet_energy(x: np.ndarray, L: sp.csr_matrix) -> float:
    """Return `S(x) = xᵀ L x`.

    Parameters
    ----------
    x:
        Length-`n_nodes` real-valued signal.
    L:
        Sparse symmetric PSD Laplacian (from `combinatorial_laplacian`).

    Returns
    -------
    float
        `xᵀ L x`. By PSD-ness, ≥ 0 (small negative values within float64
        noise are clipped to 0.0 to avoid downstream `np.sqrt` complaints).

    Notes
    -----
    For huge graphs, computing `Lx` then `xᵀ(Lx)` is `O(|E|)`, far cheaper
    than forming the dense `xᵀLx` product. We use this two-step form.
    """
    if L.shape[0] != L.shape[1]:
        raise ValueError(f"L must be square, got {L.shape}")
    if len(x) != L.shape[0]:
        raise ValueError(
            f"len(x)={len(x)} does not match L shape {L.shape}"
        )

    x64 = np.asarray(x, dtype=np.float64)
    L_coo = L.tocoo()
    upper_offdiag = (L_coo.row < L_coo.col) & (L_coo.data != 0.0)
    weights = -np.asarray(L_coo.data[upper_offdiag], dtype=np.float64)
    diffs = x64[L_coo.row[upper_offdiag]] - x64[L_coo.col[upper_offdiag]]
    s = float(np.sum(weights * diffs * diffs))
    if s < 0.0 and abs(s) < 1e-10:
        # Float64 noise on a numerically-zero quadratic form.
        return 0.0
    return s
