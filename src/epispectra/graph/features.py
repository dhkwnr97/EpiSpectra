"""Graph-spectral features for a single variant (`docs/v2_02 §5.4`).

For each variant, given:
- Its E-P contact graph for the tissue (an `EpGraph`).
- A signal `x : nodes → R` (e.g. AlphaGenome RNA-seq logFC over the nodes
  within 3 hops of the variant locus).

We emit:
- `dirichlet_energy`        scalar S(x) = xᵀ L x
- `smoothed_2hop`           mean of K_t · x over nodes within 2 hops
- `smoothed_3hop`           mean of K_t · x over nodes within 3 hops
- `local_clustering_coef`   scalar clustering coefficient at the variant node

The 2-hop / 3-hop summaries are scalars (not per-node vectors) so the feature
vector for L5 remains fixed-size across variants. Per-node vectors would
require padding and would inflate dimensionality without a clear win.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from epispectra.graph.dirichlet import dirichlet_energy
from epispectra.graph.heat_kernel import apply_heat_kernel
from epispectra.graph.laplacian import (
    EpGraph,
    combinatorial_laplacian,
    rescaled_laplacian,
)
from epispectra.util.logging import get_logger

_LOG = get_logger(__name__)


def _bfs_neighborhood(
    A: sp.csr_matrix, source: int, max_hops: int,
) -> dict[int, set[int]]:
    """Return `{hop_distance: set_of_node_indices}` for `hop ∈ {0, …, max_hops}`.

    BFS over the unweighted graph structure (we only care about reachability,
    not edge weights). Cost: `O(|E|)` worst-case.
    """
    visited: dict[int, set[int]] = {0: {source}}
    frontier: set[int] = {source}
    seen_all: set[int] = {source}
    for hop in range(1, max_hops + 1):
        next_frontier: set[int] = set()
        for node in frontier:
            start = int(A.indptr[node])
            end = int(A.indptr[node + 1])
            neighbors = A.indices[start:end]
            for nb in neighbors:
                nb_int = int(nb)
                if nb_int in seen_all:
                    continue
                next_frontier.add(nb_int)
                seen_all.add(nb_int)
        visited[hop] = next_frontier
        frontier = next_frontier
        if not frontier:
            break
    return visited


def _local_clustering_coefficient(A: sp.csr_matrix, node: int) -> float:
    """Standard local clustering coefficient: triangles through `node`
    divided by possible neighbor pairs.

        c_v = 2 · |{(i, j) : i, j ∈ N(v), (i, j) ∈ E}|  /  (k_v · (k_v − 1))

    where `k_v` is the degree of `v`. Returns 0 for `k_v < 2` (undefined).
    """
    start = int(A.indptr[node])
    end = int(A.indptr[node + 1])
    neighbors = A.indices[start:end]
    k = neighbors.size
    if k < 2:
        return 0.0
    nb_set = set(int(n) for n in neighbors)
    triangles = 0
    for nb in nb_set:
        nb_start = int(A.indptr[nb])
        nb_end = int(A.indptr[nb + 1])
        nb_neighbors = A.indices[nb_start:nb_end]
        for x in nb_neighbors:
            if int(x) in nb_set:
                triangles += 1
    # Each triangle is counted twice (once per direction).
    return float(triangles) / float(k * (k - 1))


def compute_graph_features(
    variant_node: str,
    signal_per_node: dict[str, float],
    graph: EpGraph,
    t: float = 1.0,
    M: int = 3,
    max_hops: int = 3,
) -> dict[str, float]:
    """Compute the four graph-spectral features for one variant.

    Parameters
    ----------
    variant_node:
        Stable node ID (e.g. `"chr1:12345000"`) — must be present in `graph.node_ids`.
    signal_per_node:
        Map from node ID to a real-valued signal value. Missing nodes default
        to 0.0 (the AlphaGenome model emits a value only for nodes within its
        receptive field).
    graph:
        E-P contact graph for the tissue.
    t:
        Diffusion time (default `1.0`, blueprint).
    M:
        Chebyshev order (default `3`).
    max_hops:
        Maximum BFS depth (default `3` for the 3-hop summary).

    Returns
    -------
    dict[str, float]
        Keys `dirichlet_energy`, `smoothed_2hop`, `smoothed_3hop`,
        `local_clustering_coef`.

    Raises
    ------
    KeyError
        If `variant_node` is not in `graph.node_ids`.
    """
    if variant_node not in graph.node_ids:
        raise KeyError(
            f"variant_node {variant_node!r} not in graph (n_nodes={graph.n_nodes})"
        )

    # Build the signal vector aligned to graph.node_ids
    n = graph.n_nodes
    x = np.zeros(n, dtype=np.float64)
    for i, nid in enumerate(graph.node_ids):
        x[i] = float(signal_per_node.get(nid, 0.0))

    L = combinatorial_laplacian(graph)
    L_tilde, lam_max = rescaled_laplacian(L)
    smoothed = apply_heat_kernel(x, L_tilde, lambda_max=lam_max, t=t, M=M)
    energy = dirichlet_energy(x, L)
    _LOG.debug(
        "graph features tissue=%s |V|=%d |E_nnz|=%d λ_max=%.4g energy=%.4g",
        graph.tissue, n, int(graph.adjacency.nnz / 2), lam_max, energy,
    )

    src = graph.node_ids.index(variant_node)
    hops = _bfs_neighborhood(graph.adjacency, src, max_hops=max_hops)

    def _mean_over_hops(hop_set: set[int]) -> float:
        if not hop_set:
            return 0.0
        return float(np.mean([smoothed[i] for i in hop_set]))

    nbhd_2 = hops.get(0, set()) | hops.get(1, set()) | hops.get(2, set())
    nbhd_3 = nbhd_2 | hops.get(3, set())

    return {
        "dirichlet_energy": energy,
        "smoothed_2hop": _mean_over_hops(nbhd_2),
        "smoothed_3hop": _mean_over_hops(nbhd_3),
        "local_clustering_coef": _local_clustering_coefficient(graph.adjacency, src),
    }
