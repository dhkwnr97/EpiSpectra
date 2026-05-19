# Chebyshev Approximation for the Heat Kernel — Implementation Notes

Reference loaded by the `compute-spectral-features` skill. Authoritative formulas live in `.claude/rules/spectral-conventions.md §Heat kernel` and `docs/v2_02 §5`.

## The math (brief)

We want to compute `K_t · x ≈ exp(−tL) · x` cheaply. The Chebyshev expansion of `exp(−tλ)` on the rescaled spectrum `[−1, 1]` is:

```
exp(−tλ)  ≈  Σ_{m=0}^{M} c_m(t) · T_m(λ̃)
```

with `λ̃ = 2λ/λ_max − 1`. Applied to the operator:

```
L̃ = 2L / λ_max − I
K_t · x  ≈  Σ_{m=0}^{M} c_m(t) · T_m(L̃) · x
```

The Chebyshev recursion gives `T_m(L̃) · x` from `T_{m−1}(L̃) · x` and `T_{m−2}(L̃) · x` in two sparse matvecs. Cost is `O(M · |E|)`.

## The coefficients `c_m(t)`

For the function `f(λ̃) = exp(−t · (λ_max/2) · (λ̃ + 1))` on `[−1, 1]`:

```
c_0(t) = (1/π) ∫_{-1}^{1}  f(λ̃) / √(1 − λ̃²) dλ̃
c_m(t) = (2/π) ∫_{-1}^{1}  f(λ̃) · T_m(λ̃) / √(1 − λ̃²) dλ̃,    m ≥ 1
```

In practice, compute via Gauss-Chebyshev quadrature with `2(M+1)` nodes:

```python
import numpy as np
def cheb_coeffs_for_exp_decay(t: float, lam_max: float, M: int = 3) -> np.ndarray:
    N = 2 * (M + 1)
    nodes = np.cos(np.pi * (np.arange(N) + 0.5) / N)
    f_vals = np.exp(-t * (lam_max / 2) * (nodes + 1.0))
    c = np.zeros(M + 1)
    for m in range(M + 1):
        c[m] = (2.0 / N) * np.sum(f_vals * np.cos(m * np.pi * (np.arange(N) + 0.5) / N))
    c[0] /= 2.0
    return c
```

## `λ_max` estimation

For a large sparse Laplacian, do **not** compute the full spectrum. Use Lanczos via `scipy.sparse.linalg.eigsh(L, k=1, which='LM')`. For a graph of `|V| ≈ 1e5` and `|E| ≈ 1e6`, this completes in seconds. Cache `λ_max` per tissue under `interim/cache/lambda_max_{tissue}.npy`.

## torch-geometric API

`torch_geometric.nn.ChebConv` accepts `K` Chebyshev terms (so `K = M + 1`). Verify against:

```python
import torch
from torch_geometric.nn import ChebConv
# K=4 corresponds to M=3 in our notation
conv = ChebConv(in_channels=1, out_channels=1, K=4, normalization='sym')
```

Note `normalization='sym'` corresponds to the symmetric normalized Laplacian `L_sym = I − D^{-1/2} A D^{-1/2}`. The blueprint uses the **combinatorial** Laplacian `L = D − A`. Pick one and document; if you use `L_sym` instead of `L`, the Dirichlet energy formula changes and the `K_t` interpretation shifts. Default for this project: **combinatorial** `L`.

## Verification on toy graph (mandatory unit test)

```python
# tests/test_graph_heat_kernel.py
def test_chebyshev_vs_direct():
    # 10-node ring graph
    n = 10
    A = np.zeros((n, n))
    for i in range(n):
        A[i, (i + 1) % n] = A[(i + 1) % n, i] = 1.0
    L = np.diag(A.sum(axis=1)) - A
    x = np.random.default_rng(42).normal(size=n)
    t = 1.0

    # Direct (small enough to use expm)
    from scipy.linalg import expm
    K_direct = expm(-t * L) @ x

    # Chebyshev approximation
    K_cheb = chebyshev_heat_kernel(L=L, x=x, t=t, M=3)

    np.testing.assert_allclose(K_cheb, K_direct, rtol=1e-2)
```

A relative error below 1% on small graphs is the bar. Larger errors suggest `M = 3` is too low for the chosen `t` — increase to `M = 5` and re-test.

## Numerical pitfalls

- If `λ_max` is much smaller than expected (e.g., disconnected graph), Chebyshev expansion is fine but the heat kernel won't propagate across disconnected components. Document graph connectivity in the tissue manifest.
- For very long diffusion times `t > 5`, `M = 3` is insufficient. The default `t = 1.0` is well-behaved.
- The Chebyshev recursion can accumulate rounding error in float32. Use float64 for the L̃ recursion; cast back to float32 for storage if needed.
