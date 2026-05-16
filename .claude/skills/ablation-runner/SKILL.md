---
name: ablation-runner
description: |
  Use when the user asks to "run the ablation", "compare lenses", "test if Fourier adds value", or invokes the ablation matrix from docs/v2_06 §4. Executes the A0–A5 leave-one-out ablation grid (5-fold GroupKFold over locus_id, chr8+chr22 held out) and reports ΔAUPRC with paired-bootstrap 95% CIs + Bonferroni-corrected p-values across the 5 lens contrasts.
  Not for: single-model training runs, hyperparameter sweeps, or fitting one fold. Not a substitute for /verify-phase (which runs lint+tests+smoke+sanity).
version: 0.1.0
allowed-tools: Read, Glob, Grep, Edit(src/ablation/**), Edit(scripts/**), Edit(manifests/**), Write(src/ablation/**), Write(scripts/**), Write(manifests/**), Bash(uv run:*), Bash(uv run python:*), mcp__Context7__resolve-library-id, mcp__Context7__query-docs
---

# Ablation Runner (A0–A5)

## When to Use

- Phase M5 result-generation step.
- User asks "does the wavelet/Fourier/graph lens add value?".
- User asks "compare to TabPFN-Wide".
- After every significant change to `src/features/`, `src/spectral/`, or `src/conformal/`.

## Ablation matrix

| Run | Definition | Tests claim |
|---|---|---|
| A0 | Full model: AlphaGenome + fSuSiE + DFT + heat-kernel + Mondrian CP | Baseline |
| A1 | A0 − Mondrian CP (point predictions only) | CP adds calibrated coverage, not raw accuracy |
| A2 | A0 − fSuSiE features | Wavelet lens contributes ≥ 2% ΔAUPRC |
| A3 | A0 − DFT features (F_1..F_8) | Fourier lens contributes ≥ 2% ΔAUPRC |
| A4 | A0 − heat-kernel features | Graph-Laplacian lens contributes ≥ 2% ΔAUPRC |
| A5 | A0 with LightGBM replaced by **TabPFN-Wide** (community-likes top quartile for small-N tabular) | TabPFN does not dominate; LightGBM is the right base |

5 contrasts (A0 vs A1..A5) × 5 folds = 25 paired evaluations per metric.

## Procedure

1. **Read context.**
   - `docs/v2_06_validation_plan.md §4` — ablation grid definition
   - `docs/v2_04 §3` — CV (`GroupKFold` on `locus_id`, chr8+chr22 holdout)
   - `docs/v2_05 §2 L5` — LightGBM base learner specification
2. **Verify Context7-resolved APIs** before touching `src/ablation/`:
   - `mcp__Context7__query-docs` for `flaml.AutoML`, `lightgbm.LGBMRegressor`, `mapie.regression.MapieRegressor`.
   - For A5 only: `mcp__Context7__query-docs` for `tabpfn` (verify the wide variant is current).
3. **Materialize splits** once: 5-fold `GroupKFold(groups=locus_id)`, chr8 + chr22 held out as the **external** test set. Persist to `manifests/splits_{git_sha}.json`.
4. **For each ablation run A_k (k = 0..5):**
   - Build the feature matrix per the ablation definition.
   - Fit LightGBM (or TabPFN-Wide for A5) on each training fold; calibrate Mondrian CP on the calibration split unless A1.
   - Predict on the held-out fold; record `y_true, y_pred, y_lower, y_upper, tissue, locus_id`.
   - Run the **sanity-check-suite** skill on the predictions. A FAIL aborts the entire ablation.
5. **Paired bootstrap CIs.** For each contrast (A0 vs A_k), compute paired ΔAUPRC across folds; bootstrap `B = 1000` resamples on the **locus** level (not variant level — preserves grouping).
6. **Multiple-testing correction.** Bonferroni across the 5 contrasts (A1..A5). Report adjusted p-values; primary threshold `p_adj < 0.05`.
7. **Decision rule (project-level, per blueprint v2_06 §4.3):**
   - "Spectral trinity" claim is supported if **each** of A2, A3, A4 shows ΔAUPRC ≥ 2 percentage points with `p_adj < 0.05`.
   - "Calibration matters" claim is supported if A1 shows coverage drop ≥ 5 pp with `p_adj < 0.05`.
   - "LightGBM is the right base" claim is supported if A5 shows ΔAUPRC ≤ 0 (i.e., A0 ≥ A5) with `p_adj < 0.05`.
8. **Persist results.**
   - Numbers: `manifests/ablation_{git_sha}.parquet`
   - Human report: `intfiles/phase_5_ablation_report.md` (Markdown table + interpretation)
   - Append a row to `manifests/run_log.md`.

## Inputs

- `splits`: produced by step 3 (or pre-existing for re-run).
- `features_all`: the full feature parquet from M3 / M4.
- `targets`: regression / classification targets per the phase.
- `tissues`: subset to ablate over (default: all GTEx tissues present in `features_all`).

## Outputs

- `manifests/ablation_{git_sha}.parquet`:
  ```
  run_id        str    A0..A5
  fold          i8     0..4
  tissue        str
  auprc         f32
  auroc         f32
  coverage_a01  f32    Mondrian empirical coverage at α=0.10
  width         f32    mean interval width
  ```
- `manifests/ablation_contrasts_{git_sha}.parquet`:
  ```
  contrast      str    A0_vs_A1 .. A0_vs_A5
  delta_auprc   f32
  ci_lo         f32
  ci_hi         f32
  p_raw         f64
  p_adj_bonf    f64
  decision      str    SUPPORTED | NOT_SUPPORTED | INCONCLUSIVE
  ```
- `intfiles/phase_5_ablation_report.md` — table + 3-sentence interpretation per contrast.

## Gotchas

- (empty — populate from failures)

## See Also

- `.claude/skills/sanity-check-suite` — required before persisting any A_k result
- `docs/v2_06 §4` — ablation grid spec
- `docs/v2_04 §3` — CV protocol
- `.claude/rules/statistical-safeguards.md`
