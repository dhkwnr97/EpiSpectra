---
name: compute-spectral-features
description: |
  Use when implementing or modifying DFT spectral features (F1-F8), the Chebyshev heat-kernel propagation, or Dirichlet energy. Trigger phrases: "compute spectral features", "DFT", "heat kernel", "graph smoothing", "Chebyshev", "Dirichlet energy". Triggers on edits under src/spectral/**, src/graph/**, or tests touching those paths.
  Not for: fSuSiE wavelet lens (use run-fsusie-bridge), data loading (the data-schema rule handles that), or model training (use ablation-runner).
version: 0.1.0
allowed-tools: Read, Glob, Grep, Edit(src/spectral/**), Edit(src/graph/**), Edit(src/features/**), Edit(tests/**), Write(src/spectral/**), Write(src/graph/**), Write(src/features/**), Write(tests/**), Bash(uv:*), Bash(pytest:*), mcp__Context7__*
---

# Compute Spectral Features (Fourier + Graph-Spectral)

## When to Use

- Implementing F₁–F₈ DFT features on a 1 Mb windowed epigenomic signal (`docs/v2_02 §4`).
- Implementing the Chebyshev heat-kernel propagation on the E-P contact graph (`docs/v2_02 §5`).
- Computing the Dirichlet energy scalar `S(x) = xᵀ L x`.
- Adding multi-scale variants (500 kb / 1 Mb / 2 Mb windows) for the supplementary ablation.

## Procedure

1. Re-confirm conventions in `.claude/rules/spectral-conventions.md` — symbols here are authoritative.
2. **Always consult Context7 before writing API calls.** Library APIs drift; pinned versions do not save you from incorrect call signatures.
   - `mcp__Context7__resolve-library-id` → e.g., `"scipy"`, `"torch-geometric"`.
   - `mcp__Context7__query-docs` → e.g., `"scipy.fft.fft"`, `"torch_geometric.nn.ChebConv"`.
3. **DFT implementation (Fourier lens):**
   - Follow the **non-negotiable pre-processing order**: boundary mask → mean-subtract → Hann window → DFT.
   - Compute `P_k = |X_k|²/N` on positive frequencies only (`k = 1, …, ⌊N/2⌋`).
   - Compute `p_k = P_k / Σ P_j`.
   - Implement F₁…F₈ exactly per the table in `.claude/rules/spectral-conventions.md`.
   - Emit **NaN** (not 0) for `F_3, F_5, F_6, F_8` when `x` is constant after mean subtraction.
4. **Heat kernel (Graph-spectral lens):**
   - Build the E-P graph from `contact_edges` parquet (schema in `.claude/rules/data-schema.md`).
   - Rescale `L̃ = 2L/λ_max − I` **before** Chebyshev recursion (spec ⊂ `[−1, 1]`).
   - Use `torch_geometric.nn.ChebConv` with `K = 3 + 1 = 4` Chebyshev terms (the API counts `K = M + 1`).
   - Verify on a toy graph (`|V| ≤ 50`) against `scipy.linalg.expm(-tL)`; relative error < 1%.
5. **Dirichlet energy:** straightforward sparse matvec `x.T @ (L @ x)`; do not use dense form for `|V| > 1000`.
6. **Tests (mandatory):**
   - Synthetic sine wave at known frequency → `F_4` matches.
   - Constant signal → `F_3, F_5, F_6, F_8` are NaN.
   - 1/f noise → `F_6` slope ≈ −1.
   - Permutation test for `F_1` on a real tissue slice (P3 sanity).
   - Toy graph heat-kernel error vs direct matrix exp < 1%.
7. Run `uv run pytest tests/test_spectral* tests/test_graph* -q` and confirm pass before claiming completion.

## Inputs

- Per-variant binned signal `x ∈ ℝ^N`, slice of `epigenome_signal` parquet for one (variant, tissue, modality).
- Contact graph adjacency `A` (sparse COO, from `contact_edges` parquet).
- AlphaGenome node-level scores for L₄ propagation (from Zarr cache).

## Outputs

- `processed/features/dft.parquet` — one row per (variant, tissue, modality), columns `F_1, …, F_8`.
- `processed/features/graph.parquet` — per variant: 2-hop and 3-hop propagated AlphaGenome scores + scalar `S`.

## Gotchas

- (empty — populate as failures surface)

## See Also

- `references/feature-formulas.md` — F₁–F₈ corner cases and implementation notes
- `references/chebyshev-approximation.md` — heat-kernel approximation specifics
- `.claude/rules/spectral-conventions.md` — authoritative formulas
- `docs/v2_02_mathematical_notation.md §3-§5` — full notation
