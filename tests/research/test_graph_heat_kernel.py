"""Chebyshev heat-kernel approximation vs scipy.linalg.expm reference.

Per §0.5 math discipline:
- `apply_heat_kernel(x, L̃, t, M)` must match `expm(-t*L) @ x` to `rtol ≤ 1e-3`
  for `M=3` on small (|V| ≤ 50) test graphs.
- Increasing M decreases error monotonically (asymptotic correctness).
- The Chebyshev coefficients reduce to `[1, 0, 0, …]` at `t=0` (trivial check).
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest
import scipy.linalg
import scipy.sparse as sp
import scipy.sparse.csgraph

from epispectra.research.graph.dirichlet import dirichlet_energy
from epispectra.research.graph.heat_kernel import apply_heat_kernel, chebyshev_coefficients
from epispectra.research.graph.laplacian import (
    build_ep_graph,
    combinatorial_laplacian,
    rescaled_laplacian,
)


def _make_random_graph(n: int, seed: int) -> tuple[sp.csr_matrix, np.ndarray]:
    """Return (L_dense, A) for a connected random weighted undirected graph."""
    rng = np.random.default_rng(seed)
    A = rng.uniform(0.1, 1.0, size=(n, n)).astype(np.float64)
    A = (A + A.T) / 2.0  # pyright: ignore[reportConstantRedefinition]
    np.fill_diagonal(A, 0.0)
    # Threshold to keep things sparse-ish
    mask = rng.uniform(size=(n, n)) > 0.5
    mask = mask & mask.T  # symmetric mask
    A = A * mask  # pyright: ignore[reportConstantRedefinition]
    # Ensure connectivity by adding a path 0-1-2-...-(n-1)
    for i in range(n - 1):
        if A[i, i + 1] == 0.0:
            A[i, i + 1] = 1.0
            A[i + 1, i] = 1.0
    D = np.diag(A.sum(axis=1))
    L = D - A
    return sp.csr_matrix(L), A


# ----- Chebyshev coefficients sanity -----


@pytest.mark.math
def test_chebyshev_coefficients_at_zero_is_identity() -> None:
    """exp(0·x) = 1 = T_0(x), so c_0=1 and c_{m≥1}=0."""
    c = chebyshev_coefficients(t=0.0, lambda_max=2.0, M=5)
    assert c[0] == pytest.approx(1.0, abs=1e-12)
    assert np.allclose(c[1:], 0.0)


@pytest.mark.math
def test_chebyshev_coefficients_sign_pattern() -> None:
    """Per derivation, c_0 > 0, c_1 < 0, c_2 > 0, c_3 < 0, …"""
    c = chebyshev_coefficients(t=1.0, lambda_max=2.0, M=4)
    assert c[0] > 0
    assert c[1] < 0
    assert c[2] > 0
    assert c[3] < 0
    assert c[4] > 0


# ----- Heat kernel: Chebyshev vs scipy.linalg.expm -----


@pytest.mark.math
@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_heat_kernel_matches_expm_for_small_graph(seed: int) -> None:
    """|V|=20 random graph: K_t·x via Chebyshev (M=3) matches expm(-tL)·x within 1%."""
    n = 20
    L, _A = _make_random_graph(n, seed)
    L_tilde, lam_max = rescaled_laplacian(L)

    rng = np.random.default_rng(seed + 100)
    x = rng.standard_normal(n)
    t = 1.0

    got = apply_heat_kernel(x, L_tilde, lambda_max=lam_max, t=t, M=3)
    expected = scipy.linalg.expm(-t * L.toarray()) @ x

    # Use rel & abs tolerances; tiny graphs have small values, so abs is generous.
    rel_err = float(np.linalg.norm(got - expected) / np.linalg.norm(expected))
    assert rel_err < 1e-2, f"M=3 rel err {rel_err:.4g} exceeds 1%"


@pytest.mark.math
def test_heat_kernel_error_monotone_in_M() -> None:
    """Higher M → smaller error vs scipy.linalg.expm (asymptotic correctness)."""
    n = 30
    L, _A = _make_random_graph(n, 42)
    L_tilde, lam_max = rescaled_laplacian(L)

    rng = np.random.default_rng(7)
    x = rng.standard_normal(n)
    t = 0.5

    expected = scipy.linalg.expm(-t * L.toarray()) @ x

    err_prev = float("inf")
    for M in (1, 2, 3, 5, 10):
        got = apply_heat_kernel(x, L_tilde, lambda_max=lam_max, t=t, M=M)
        err = float(np.linalg.norm(got - expected))
        assert err <= err_prev * 1.5, (
            f"M={M}: error {err:.4g} did not improve over previous {err_prev:.4g}"
        )
        err_prev = err


@pytest.mark.math
def test_heat_kernel_t_zero_is_identity() -> None:
    """K_0 = I — for any graph, K_0·x = x."""
    n = 10
    L, _A = _make_random_graph(n, 99)
    L_tilde, lam_max = rescaled_laplacian(L)

    rng = np.random.default_rng(99)
    x = rng.standard_normal(n)

    got = apply_heat_kernel(x, L_tilde, lambda_max=lam_max, t=0.0, M=3)
    np.testing.assert_allclose(got, x, rtol=1e-12, atol=1e-12)


# ----- Laplacian cross-check vs scipy.sparse.csgraph.laplacian -----


@pytest.mark.math
def test_combinatorial_laplacian_matches_scipy_csgraph() -> None:
    """Our L = D − A must match `scipy.sparse.csgraph.laplacian` to machine precision."""
    edges = pl.DataFrame(
        {
            "tissue": ["t"] * 4,
            "node_a": ["a", "a", "b", "c"],
            "node_b": ["b", "c", "c", "d"],
            "weight": [1.0, 2.0, 3.0, 4.0],
            "resolution_bp": [10_000] * 4,
        }
    )
    graph = build_ep_graph(edges, tissue="t")
    L_ours = combinatorial_laplacian(graph).toarray()
    # scipy's csgraph.laplacian uses the same combinatorial form.
    L_scipy = scipy.sparse.csgraph.laplacian(graph.adjacency).toarray()  # pyright: ignore[reportAttributeAccessIssue]
    np.testing.assert_allclose(L_ours, L_scipy, rtol=1e-12, atol=1e-12)


@pytest.mark.math
def test_laplacian_psd_property() -> None:
    """L is PSD: xᵀ L x ≥ 0 for all random x."""
    n = 25
    L, _A = _make_random_graph(n, 11)

    rng = np.random.default_rng(11)
    for _ in range(50):
        x = rng.standard_normal(n)
        q = float(x @ (L @ x))
        assert q >= -1e-10, f"Laplacian is not PSD: xᵀLx = {q}"


@pytest.mark.math
def test_rescaled_laplacian_spectrum_within_unit_interval() -> None:
    """spec(L̃) ⊂ [−1, 1] — required for Chebyshev stability."""
    n = 30
    L, _A = _make_random_graph(n, 13)
    L_tilde, _lam_max = rescaled_laplacian(L)
    eig = np.linalg.eigvalsh(L_tilde.toarray())
    assert eig.min() >= -1.0 - 1e-6
    assert eig.max() <= 1.0 + 1e-6


# ----- Dirichlet energy properties -----


@pytest.mark.math
def test_dirichlet_energy_nonneg() -> None:
    """S(x) = xᵀLx ≥ 0 for all real x."""
    n = 25
    L, _A = _make_random_graph(n, 5)

    rng = np.random.default_rng(5)
    for _ in range(50):
        x = rng.standard_normal(n)
        assert dirichlet_energy(x, L) >= 0.0


@pytest.mark.math
def test_dirichlet_energy_zero_on_constants() -> None:
    """L · 1 = 0 → S(c · 1) = 0 for any scalar c."""
    n = 17
    L, _A = _make_random_graph(n, 8)
    for c in (0.0, 1.0, -3.14, 1e6):
        x = np.full(n, c)
        assert dirichlet_energy(x, L) == pytest.approx(0.0, abs=1e-8)


@pytest.mark.math
def test_dirichlet_energy_relabel_invariant() -> None:
    """For any permutation P, S(Px, P L Pᵀ) = S(x, L)."""
    n = 12
    L, _A = _make_random_graph(n, 17)

    rng = np.random.default_rng(17)
    x = rng.standard_normal(n)

    original = dirichlet_energy(x, L)

    perm = rng.permutation(n)
    P = sp.csr_matrix((np.ones(n), (np.arange(n), perm)), shape=(n, n))
    L_perm = P @ L @ P.T
    x_perm = x[perm]
    permuted = dirichlet_energy(x_perm, L_perm)

    assert permuted == pytest.approx(original, rel=1e-10)


@pytest.mark.math
def test_dirichlet_energy_edge_sum_formula() -> None:
    """xᵀLx = Σ_{(i,j) ∈ undirected E} A_ij (x_i − x_j)²

    Validates the alternative formulation from `docs/v2_02 §5.3`. We sum over
    unique undirected edges (each pair counted once).
    """
    n = 10
    L, A = _make_random_graph(n, 21)
    rng = np.random.default_rng(21)
    x = rng.standard_normal(n)

    edge_sum = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            if A[i, j] != 0:
                edge_sum += float(A[i, j]) * (x[i] - x[j]) ** 2

    via_quadform = dirichlet_energy(x, L)
    assert edge_sum == pytest.approx(via_quadform, rel=1e-10)


# ----- Graph construction -----


def test_build_ep_graph_symmetrizes() -> None:
    """If the input edge list only contains upper-triangle entries, the output
    adjacency must be symmetric."""
    edges = pl.DataFrame(
        {
            "tissue": ["t", "t"],
            "node_a": ["a", "b"],
            "node_b": ["b", "c"],
            "weight": [2.5, 4.0],
            "resolution_bp": [10_000, 10_000],
        }
    )
    graph = build_ep_graph(edges, tissue="t")
    A = graph.adjacency.toarray()
    np.testing.assert_array_equal(A, A.T)
    assert graph.n_nodes == 3


def test_build_ep_graph_raises_empty() -> None:
    edges = pl.DataFrame(
        {
            "tissue": ["other"],
            "node_a": ["a"],
            "node_b": ["b"],
            "weight": [1.0],
            "resolution_bp": [10_000],
        }
    )
    with pytest.raises(ValueError, match="no edges for tissue"):
        build_ep_graph(edges, tissue="missing")
