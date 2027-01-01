"""Graph-spectral features for a single variant (`docs/v2_02 §5.4`)."""

from __future__ import annotations

from typing import cast

import numpy as np
import scipy.sparse as sp

from epispectra.research.graph.dirichlet import dirichlet_energy
from epispectra.research.graph.heat_kernel import apply_heat_kernel
from epispectra.research.graph.laplacian import (
    EpGraph,
    combinatorial_laplacian,
    rescaled_laplacian,
)
from epispectra.util.logging import get_logger

_LOG = get_logger(__name__)


def _within_hop_masks(
    A: sp.csr_matrix,
    src: int,
    max_hops: int,
) -> list[np.ndarray]:
    """Return `masks` where `masks[h]` is a boolean array (len = n_nodes) of all
    nodes within ≤ `h` hops of `src`.

    Uses ONE sparse mat-vec per hop (C-level) instead of a Python per-neighbor
    BFS.  On a dense Hi-C contact graph (avg degree ~237) the 3-hop frontier
    spans tens of thousands of nodes; the old `for nb in neighbors` loop did
    millions of interpreter-level iterations per variant.  All `A` weights are
    positive (build_ep_graph), so `A @ frontier > 0` ⇔ reachable — the node
    sets are identical to the structural BFS.
    """
    n = cast(tuple[int, int], A.shape)[0]
    within = np.zeros(n, dtype=bool)
    within[src] = True
    frontier = np.zeros(n, dtype=bool)
    frontier[src] = True
    masks: list[np.ndarray] = [within.copy()]
    for _h in range(1, max_hops + 1):
        if not frontier.any():
            masks.append(within.copy())
            continue
        reached = (A @ frontier.astype(np.float64)) > 0.0  # one SpMV, O(|E|)
        new_frontier = reached & ~within
        within |= new_frontier
        frontier = new_frontier
        masks.append(within.copy())
    return masks


def _local_clustering_coefficient(A: sp.csr_matrix, node: int) -> float:
    r"""Local clustering coefficient at `node`, vectorized (C-level).

        c_v = (directed edges among N(v)) / (k_v (k_v - 1))

    Identical value to the previous double-Python-loop form, but the triangle
    count is `A[N][:, N].nnz` (sparse submatrix) instead of an interpreter-level
    neighbor-pair loop — ~10x faster on high-degree Hi-C nodes, releases the GIL.
    """
    start = int(A.indptr[node])
    end = int(A.indptr[node + 1])
    neighbors = A.indices[start:end]
    k = neighbors.size
    if k < 2:
        return 0.0
    sub = A[neighbors][:, neighbors]          # k×k adjacency among neighbors
    return float(sub.nnz) / float(k * (k - 1))


def compute_graph_features(
    variant_node: str,
    signal_per_node: dict[str, float],
    graph: EpGraph,
    t: float = 1.0,
    M: int = 3,
    max_hops: int = 3,
    *,
    spectral: tuple[sp.csr_matrix, sp.csr_matrix, float] | None = None,
) -> dict[str, float]:
    """Compute the four graph-spectral features for one variant.

    Output is numerically identical to the previous implementation; only the
    per-variant cost changed (O(1) node lookups, signal vector built from the
    ~100 nonzero signal keys instead of all n nodes, and a sparse-mat-vec
    k-hop BFS instead of a Python per-neighbor traversal).
    """
    idx_of = graph.node_to_index  # O(1) dict (laplacian.EpGraph)
    src = idx_of.get(variant_node)
    if src is None:
        raise KeyError(
            f"variant_node {variant_node!r} not in graph (n_nodes={graph.n_nodes})"
        )

    # Build the signal vector from the (sparse) signal keys only.
    n = graph.n_nodes
    x = np.zeros(n, dtype=np.float64)
    for nid, val in signal_per_node.items():
        j = idx_of.get(nid)
        if j is not None:
            x[j] = float(val)

    if spectral is None:
        # Inline path — preserved for single-variant calls and tests.
        L = combinatorial_laplacian(graph)
        L_tilde, lam_max = rescaled_laplacian(L)
    else:
        L, L_tilde, lam_max = spectral  # pyright: ignore[reportConstantRedefinition]

    smoothed = apply_heat_kernel(x, L_tilde, lambda_max=lam_max, t=t, M=M)
    energy = dirichlet_energy(x, L)
    _LOG.debug(
        "graph features tissue=%s |V|=%d |E_nnz|=%d λ_max=%.4g energy=%.4g",
        graph.tissue,
        n,
        int(graph.adjacency.nnz / 2),
        lam_max,
        energy,
    )

    masks = _within_hop_masks(graph.adjacency, src, max_hops)
    mask_2 = masks[min(2, len(masks) - 1)]  # within ≤2 hops (= hop0∪hop1∪hop2)
    mask_3 = masks[min(3, len(masks) - 1)]  # within ≤3 hops

    def _mean_over_mask(mask: np.ndarray) -> float:
        cnt = int(mask.sum())
        if cnt == 0:
            return 0.0
        return float(smoothed[mask].sum() / cnt)

    return {
        "dirichlet_energy": energy,
        "smoothed_2hop": _mean_over_mask(mask_2),
        "smoothed_3hop": _mean_over_mask(mask_3),
        "local_clustering_coef": _local_clustering_coefficient(graph.adjacency, src),
    }