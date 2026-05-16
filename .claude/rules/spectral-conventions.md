---
description: "Mathematical conventions for the three spectral lenses (wavelet, Fourier, graph-Laplacian). Symbols are authoritative; do not redefine."
paths:
  - "src/spectral/**"
  - "src/graph/**"
  - "src/features/**"
  - "src/fsusie/**"
  - "tests/test_spectral*"
  - "tests/test_dft*"
  - "tests/test_heat*"
  - "tests/test_graph*"
---

# Spectral Conventions

<!-- last_reviewed: 2026-05-16 · owner: @user · update_when: docs/v2_02_mathematical_notation.md is revised -->

Source of truth: `docs/v2_02_mathematical_notation.md`. Reference — **do not redefine**. Conceptual motivation: `docs/v2_01_spectral_framework.md`.

## Notation disambiguation (critical — collisions cause real bugs)

| Symbol | Meaning | Common collision to avoid |
|---|---|---|
| `L` | Graph Laplacian, `L = D − A`, symmetric PSD | Never overload with SuSiE's number of single effects |
| `L_SuSiE` | Number of single-effect components in fSuSiE (default 10) | Always write the subscript; do not abbreviate as `L` |
| `α` (MAPIE) | Miscoverage rate (default 0.10 → 90% coverage) | Distinct from fSuSiE α |
| `α` (fSuSiE) | Credible-set coverage (default 0.95) | Always qualify when ambiguous |
| `p` | Tissue index | Not the same as `p_k` |
| `p_k` | Normalized power-spectrum probability mass at frequency `k`, `Σ p_k = 1` | |
| `N` | DFT bin count (default 1000 = 1 Mb at 1 kb resolution) | |
| `n` | Bin index in `{0, …, N−1}` | |
| `k` | DFT frequency index | |
| `(λ_i, u_i)` | Eigenpairs of `L`, `0 = λ_1 ≤ … ≤ λ_{n_G}` | |
| `S(x) = xᵀLx` | Graph Dirichlet energy | Not spectral entropy (`F_3`) |
| `F_1, …, F_8` | The 8 DFT features | Always keep subscript |

## DFT pre-processing order (NON-NEGOTIABLE)

1. **Boundary exclusion** — mask bins within 50 kb of the window edge.
2. **Mean subtraction** — `x_n ← x_n − x̄`. Eliminates DC (`X_0 = 0` analytically).
3. **Hann window** — `w_n = 0.5·(1 − cos(2π·n/(N−1)))`. Reduces leakage by ~31 dB vs rectangular.
4. **DFT** — `X_k = Σ_n (w_n · x_n) · exp(−i·2π·k·n/N)` for `k = 0, …, N−1`.

Skipping or reordering any step manufactures spurious high-frequency power.

## Power spectrum and frequency PMF

```
P_k  = |X_k|² / N             for k = 1, …, ⌊N/2⌋    (one-sided, DC excluded)
p_k  = P_k / Σ_{j=1}^{⌊N/2⌋} P_j
F̄    = Σ k · p_k              (mean frequency index)
```

The proportionality constant from windowing (Hann energy gain `Σ wₙ²/N ≈ 0.375`) is **consistent across variants**, so relative features `F_3, F_4, F_6, F_7` are window-invariant. Absolute features `F_1, F_2` must be computed under a **consistent windowing convention** throughout the project — we use windowed throughout.

## DFT features F₁–F₈ (authoritative)

| # | Symbol | Formula | Domain |
|---|---|---|---|
| 1 | `F_1` (high-freq power) | `Σ_{k > k*} P_k` | `[0, Σ P_k]` |
| 2 | `F_2` (low-freq power)  | `Σ_{k ≤ k*} P_k` | `[0, Σ P_k]` |
| 3 | `F_3` (spectral entropy, **bits**) | `−Σ p_k · log₂ p_k` | `[0, log₂(⌊N/2⌋)]` |
| 4 | `F_4` (peak frequency) | `argmax_k P_k` (smallest `k` on ties) | `{1, …, ⌊N/2⌋}` |
| 5 | `F_5` (bandwidth) | `√(Σ p_k · (k − F̄)²)` | `≥ 0` |
| 6 | `F_6` (spectral slope) | OLS slope of `log P_k` vs `log k` | typically `[−3, 0]` |
| 7 | `F_7` (H/L ratio) | `F_1 / (F_2 + 1e-9)` | `≥ 0` |
| 8 | `F_8` (excess kurtosis) | `Σ p_k · (k − F̄)⁴ / F_5⁴ − 3` | `ℝ` |

Default cutoff `k* = ⌊N/4⌋` (≡ 4 kb wavelength). Tunable by FLAML.

**Edge case**: if `x` is constant after mean subtraction, `P_k ≡ 0` for `k ≥ 1`. Emit **NaN** for `F_3, F_5, F_6, F_8`. Do **not** default to 0 — LightGBM has native missing-value handling.

## Heat kernel (Chebyshev approximation)

```
L̃  = 2L/λ_max − I          (rescale to spec ⊂ [−1, 1])
K_t · x  ≈  Σ_{m=0}^{M} c_m(t) · T_m(L̃) · x,   M = 3 default
```

- Library: `torch_geometric.nn.ChebConv` or hand-coded recursion (document choice in commit message).
- Never compute `expm(−tL)` directly for `|V| > 1000` — `O(n³)` is infeasible.
- Cost is `O(M · |E|)` per application; sparse matvec only.
- Verify against `scipy.linalg.expm` on a toy graph (`|V| ≤ 50`) in unit tests.

## Dirichlet energy

```
S(x) = xᵀ L x = (1/2) · Σ_{(i,j)∈E} A_ij · (x_i − x_j)²
```

High `S` → abrupt local discontinuity in the regulatory network around the variant. Low `S` → smooth propagation. Invariant to graph relabeling.

## fSuSiE outputs feeding L5

| Feature | Default |
|---|---|
| Wavelet family | Daubechies db4 |
| `L_SuSiE` | 10 |
| Credible-set coverage α | 0.95 |
| Output columns | `pip`, `cs_id`, `cs_size`, `theta_hat_j1`, …, `theta_hat_j5` (per-scale scalar effects) |
| Fallback on non-convergence | `SuSiE-RSS` on summary stats; log `fallback_used = "SuSiE-RSS"` to `manifests/run_log.md` |

## When in doubt

Re-read `docs/v2_02_mathematical_notation.md` rather than guessing. If a formula appears wrong, **do not patch** — open a `intfiles/notation_query_{date}.md` note and ask the user.
