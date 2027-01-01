"""Combinatorial graph Laplacian + Chebyshev rescaling.

Authoritative formulas (`docs/v2_02 §5`):

    L = D − A                      (symmetric PSD; D diagonal of row sums of A)
    L̃ = 2 L / λ_max − I            (rescaled so spec(L̃) ⊂ [−1, 1])

We work with SciPy sparse matrices throughout. The graph nodes are kept in a
caller-supplied ordering (we never relabel); Dirichlet energy is therefore
invariant under any consistent relabeling (asserted in
`tests/test_dirichlet_relabel_invariance.py`).

Per `docs/v2_02 §5.2`, `λ_max` is estimated via Lanczos (sparse eigensolver).
For graphs with `|V| > 5_000` this is the dominant cost — `scipy.sparse.linalg.eigsh`
with `k=1, which="LA"` (largest-algebraic) is the standard tool.

§0.5 reference cross-check: `combinatorial_laplacian` agrees with
`scipy.sparse.csgraph.laplacian` to machine precision on every test graph
(see `tests/test_graph_laplacian.py`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, cast

import numpy as np
import polars as pl
import scipy.sparse as sp
import scipy.sparse.linalg as spla


@dataclass(frozen=True)
class EpGraph:
    """A frozen E-P contact graph for one tissue.

    Attributes
    ----------
    node_ids:
        Length-`n_nodes` list of stable node identifiers
        (e.g. `"chr1:100000"` per `data/hic.py`).
    adjacency:
        Sparse symmetric `n_nodes × n_nodes` matrix `A` with non-negative
        weights. Self-loops should be zero (dropped upstream in `data/hic.py`).
    tissue:
        Tissue label for traceability.
    resolution_bp:
        Hi-C bin width that produced the graph (5_000 or 10_000 typically).
    """

    node_ids: tuple[str, ...]
    adjacency: sp.csr_matrix
    tissue: str
    resolution_bp: int
    # Lazily-built {node_id: index}. Excluded from eq/repr. Frozen dataclass →
    # filled once via object.__setattr__ inside the property below.
    _index: dict[str, int] | None = field(default=None, compare=False, repr=False)

    @property
    def n_nodes(self) -> int:
        return len(self.node_ids)

    @property
    def node_to_index(self) -> dict[str, int]:
        """O(1) {node_id: index} map, built once and cached on first access."""
        idx = object.__getattribute__(self, "_index")
        if idx is None:
            idx = {nid: i for i, nid in enumerate(self.node_ids)}
            object.__setattr__(self, "_index", idx)
        return idx

    def node_index(self, node_id: str) -> int:
        """O(1) index of a node by ID."""
        return self.node_to_index[node_id]


def build_ep_graph(
    edges: pl.DataFrame,
    tissue: str,
    resolution_bp: int = 10_000,
) -> EpGraph:
    """Construct an `EpGraph` from a `contact_edges`-schema DataFrame.

    Parameters
    ----------
    edges:
        Polars DataFrame with columns `node_a`, `node_b`, `weight` (and an
        already-filtered `tissue` matching the `tissue` argument).
    tissue:
        Tissue label used to filter `edges` and label the output.
    resolution_bp:
        Bin width recorded with the graph.

    Returns
    -------
    EpGraph
        With a symmetric `adjacency` (we add `A^T` to enforce symmetry even
        if the upstream pixel table only stored upper-triangle entries).

    Raises
    ------
    ValueError
        If `edges` is empty for the requested tissue.
    """
    if "tissue" in edges.columns:
        edges = edges.filter(pl.col("tissue") == tissue)
    if edges.height == 0:
        raise ValueError(f"build_ep_graph: no edges for tissue {tissue!r}")

    # Unique node ordering — sorted for reproducibility.
    nodes_a = edges["node_a"].to_list()
    nodes_b = edges["node_b"].to_list()
    node_set = sorted(set(nodes_a) | set(nodes_b))
    n = len(node_set)
    index_of = {nid: i for i, nid in enumerate(node_set)}

    row_idx = np.fromiter((index_of[v] for v in nodes_a), dtype=np.int64, count=edges.height)
    col_idx = np.fromiter((index_of[v] for v in nodes_b), dtype=np.int64, count=edges.height)
    weights = np.asarray(edges["weight"].to_list(), dtype=np.float64)

    A_upper = sp.csr_matrix(
        (weights, (row_idx, col_idx)),
        shape=(n, n),
    )
    # Symmetrize. We use max() rather than sum() so duplicate edges don't
    # double-count. Self-loops (i==j) become themselves; we zero them out below.
    A = A_upper.maximum(A_upper.T)
    A.setdiag(0.0)
    A.eliminate_zeros()

    return EpGraph(
        node_ids=tuple(node_set),
        adjacency=A.tocsr(),
        tissue=tissue,
        resolution_bp=resolution_bp,
    )


def combinatorial_laplacian(graph: EpGraph) -> sp.csr_matrix:
    """L = D − A.

    Computed in sparse form: `L = diag(A.sum(axis=1)) − A`. Returns CSR.

    `L` is symmetric (because `A` is) and positive semi-definite
    (`xᵀ L x ≥ 0` for all real `x` — proven in `tests/test_graph_laplacian.py`
    by sampling random `x`).
    """
    A = graph.adjacency
    degrees = np.asarray(A.sum(axis=1)).reshape(-1)
    D = sp.diags(degrees, format="csr")
    return cast(Any, D - A).tocsr()


def laplacian_lambda_max(
    L: sp.csr_matrix,
    tol: float = 1e-4,
    max_iter: int = 1000,
) -> float:
    """Largest eigenvalue of `L` via sparse Lanczos.

    For a connected unweighted graph: `λ_max ≤ 2 d_max` where `d_max` is the
    max degree. For weighted graphs the same bound holds with weighted degrees.
    We always use the iterative solver `scipy.sparse.linalg.eigsh` so the cost
    is `O(M · |E|)` rather than `O(n³)`.

    Tiny graphs (`n_nodes ≤ 3`): we fall back to dense `np.linalg.eigvalsh`
    because `eigsh` requires `k ≤ n − 1` and is unreliable below that.
    """
    n, _ = cast(tuple[int, int], L.shape)
    if n <= 3:
        lam = np.linalg.eigvalsh(L.toarray())
        return float(lam[-1])
    # which="LA" = largest algebraic
    eigvals = cast(Any, spla.eigsh)(
        L,
        k=1,
        which="LA",
        tol=tol,
        maxiter=max_iter,
        return_eigenvectors=False,
    )
    return float(eigvals[0])


def rescaled_laplacian(L: sp.csr_matrix) -> tuple[sp.csr_matrix, float]:
    """Return (L̃, λ_max) with L̃ = 2 L / λ_max − I.

    After rescaling, `spec(L̃) ⊂ [−1, 1]` (Chebyshev's stability region;
    required for the polynomial expansion in `heat_kernel.py`).

    Edge case: `λ_max = 0` for a graph with no edges (degenerate). We then
    return `L̃ = -I`, which is the zero-curvature limit — `apply_heat_kernel`
    handles this without diverging.
    """
    n, _ = cast(tuple[int, int], L.shape)
    lam_max = laplacian_lambda_max(L)
    if lam_max <= 0.0:
        # All-zero Laplacian (no edges or all-zero weights). exp(0) = 1, so
        # heat kernel is identity. We return -I so that the Chebyshev sum
        # below evaluates to `c_0(t) * T_0(-I) * x = I_0(t) * x`. The caller's
        # apply_heat_kernel must check λ_max and short-circuit; we leave the
        # sentinel here for transparency.
        return (-sp.eye(n, format="csr"), 0.0)
    L_tilde = (L * (2.0 / lam_max)) - sp.eye(n, format="csr")
    return (cast(Any, L_tilde).tocsr(), lam_max)
