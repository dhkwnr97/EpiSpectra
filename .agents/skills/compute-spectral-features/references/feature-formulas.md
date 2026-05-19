# DFT Feature Corner Cases & Implementation Notes

Reference loaded by the `compute-spectral-features` skill. Authoritative formulas live in `.claude/rules/spectral-conventions.md` and `docs/v2_02_mathematical_notation.md §4`.

## F₃ (spectral entropy) — units are bits

Use `log2`, not `log`. The blueprint specifies base-2 explicitly. If a collaborator imports with `np.log` (natural log), the entropy will be off by a factor of `1 / ln(2) ≈ 1.4427`. The unit must be verified in tests.

## F₄ (peak frequency) — tie-breaking

If multiple `k` share `max P_k`, return the **smallest** `k` (lowest frequency). NumPy's `argmax` does this by default. Do not switch to a custom impl that picks differently — the tie-breaking matters for stability on near-flat spectra.

## F₅ (bandwidth) — definition

Centered second moment of the discrete distribution `p_k` on the frequency index `k`:
`F_5 = √(Σ p_k · (k − F̄)²)`. Units are "frequency-index units" — multiply by `1/N` (in `kb⁻¹`) for inverse-wavelength.

## F₆ (slope) — degenerate cases

If `P_k ≈ 0` for `k ≥ 1` (constant signal post mean-subtract), OLS slope is undefined → emit **NaN**. Do NOT default to 0; that corrupts LightGBM's missing-value path.

`scipy.stats.linregress` is fine, but use `log10` consistently on both axes; document which base in the column comment.

## F₇ (H/L ratio) — epsilon

`F_7 = F_1 / (F_2 + ε)` with `ε = 1e-9`. This is a magic number; do not change without ablating. The epsilon protects against division-by-zero when `F_2 = 0` (all-high-freq signal — unusual but possible on synthetic test cases).

## F₈ (excess kurtosis) — convention

"Excess" kurtosis = raw kurtosis − 3. The blueprint follows this convention. Verify in tests against `scipy.stats.kurtosis(..., fisher=True)`. Sentinel value when undefined: NaN.

## Hann window normalization

Window energy gain `Σ w_n² / N ≈ 0.375`. Affects absolute power (F₁, F₂); does not affect relative features (F₃, F₄, F₆, F₇).

For consistency across variants, **always apply the same window**. Mixing windowed and unwindowed F₁ across variants would corrupt LightGBM.

## Permutation test for F₁ (P3 sanity)

```python
def f1_permutation_test(signal: np.ndarray, n_perm: int = 200) -> tuple[float, float]:
    """Return (observed_F1, paired_wilcoxon_p)."""
    obs_F1 = compute_F1(signal)
    perm_F1s = np.array([compute_F1(np.random.permutation(signal)) for _ in range(n_perm)])
    # One-sided: observed < permuted (real F1 should be SMALLER if it's binning-artifact-driven... 
    # wait — re-read P3: "the permuted F1 is not significantly smaller than the original" → 
    # observed F1 should be GREATER than permuted (real signal). 
    # Re-check docs/v2_04 §1 P3 before relying on this docstring.)
    ...
```

**Important**: re-read `docs/v2_04 §1 P3` to confirm the direction of the test before implementing — the blueprint phrasing has subtle sign conventions. When in doubt, ask the user in a note under `intfiles/notation_query_{date}.md`.

## Multi-scale ablation (optional)

The blueprint suggests computing DFT features at `N ∈ {500, 1000, 2000}` and letting FLAML/SHAP choose. If implementing:

- Store as separate parquet columns: `F_1_500kb`, `F_1_1Mb`, `F_1_2Mb`, etc.
- 24 features total instead of 8.
- This is an A3 supplementary configuration, not the main A0.
