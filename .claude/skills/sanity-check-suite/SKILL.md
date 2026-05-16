---
name: sanity-check-suite
description: |
  Use before reporting any numerical result (AUPRC, AUROC, coverage, calibration). Use when the user says "is this result trustworthy", "run the sanity checks", "P1 through P5", or invokes /verify-phase. Executes the five mandatory pre-result checks from docs/v2_04 §1 (locus leakage, LD-panel match, DFT-leakage permutation test, AlphaGenome scaling, Mondrian per-tissue coverage) and writes a PASS/FAIL manifest entry.
  Not for: training models, computing features, fixing bugs unrelated to result-validity. Not a substitute for the unit-test suite (use /verify-phase for combined coverage).
version: 0.1.0
allowed-tools: Read, Glob, Grep, Edit(src/sanity/**), Edit(manifests/**), Write(src/sanity/**), Write(manifests/**), Bash(uv run:*), Bash(uv run python:*), Bash(uv run pytest:*), mcp__Context7__resolve-library-id, mcp__Context7__query-docs
---

# Sanity Check Suite (P1–P5)

## When to Use

- **Mandatory** before any numerical result reaches a notebook, report, or chat reply.
- After completing a phase that produces predictions (M4, M5, M6).
- When the user asks "is this result trustworthy" or runs `/verify-phase`.
- When introducing a new tissue, new model version, or new AlphaGenome modality.

## Procedure

Execute the five checks **in order**. Stop at the first FAIL; do not run subsequent checks on a failed state. Append outcome to `manifests/run_log.md` (PASS) or `manifests/failed_runs.md` (FAIL) with timestamp, git SHA, and the offending values.

### P1 — Locus leakage

Train and test splits must not share variants within ±500kb. Build the transitive closure of `(chrom, pos)` neighborhoods and assert disjoint locus IDs across folds.

```python
# implemented in src/sanity/p1_locus_leakage.py
assert set(train_locus_ids).isdisjoint(set(test_locus_ids))
```

Threshold: zero overlap. Any overlap is a blocker.

### P2 — LD-panel concordance

For every locus used in fSuSiE: κ ≥ 0.7 vs the ancestry-matched reference panel. See `.claude/skills/run-fsusie-bridge/references/susie-troubleshooting.md §2` for the κ formula.

Threshold: `min κ ≥ 0.7` across all loci. Loci with `0.5 ≤ κ < 0.7` must be flagged `method = "susie_rss"`.

### P3 — DFT-leakage permutation test

Verify that the DFT feature `F_1` (spectral centroid) does not pick up artifacts from boundary effects. Permute the signal `B = 1000` times within each locus, recompute `F_1`, and compare the observed value against the permutation null. Use a **paired Wilcoxon signed-rank test** across loci (paired by locus_id).

Threshold: `p < 0.01` against the null that `F_1_observed = F_1_permuted`. (We *want* significance — it shows F_1 carries signal beyond the windowing artifact.)

If `p ≥ 0.01`: the DFT pipeline is broken. Inspect the order: boundary mask 50kb → mean-subtract → Hann window → DFT (non-negotiable; see `.claude/rules/spectral-conventions.md`).

### P4 — AlphaGenome standardization is train-only

Assert that the per-modality z-score normalization for AlphaGenome outputs was fit on the training fold only.

```python
# implemented in src/sanity/p4_ag_scaling.py
assert ag_scaler.fit_locus_ids_.issubset(train_locus_ids)
assert ag_scaler.fit_locus_ids_.isdisjoint(test_locus_ids)
```

Threshold: zero leakage of test-fold statistics into the scaler.

### P5 — Mondrian per-tissue coverage

Mondrian split CP must achieve per-tissue empirical coverage ≥ `0.85 · (1 − α)` on the calibration holdout. At `α = 0.10`, this is `0.85 · 0.90 = 0.765`. Use MAPIE's `MapieRegressor` (or `MapieClassifier`) with `cv="split"` and `groups=tissue`.

```python
# implemented in src/sanity/p5_mondrian_coverage.py
for t in tissues:
    cov_t = ((y_true_t >= y_lower_t) & (y_true_t <= y_upper_t)).mean()
    assert cov_t >= 0.765, f"tissue {t}: coverage {cov_t:.3f}"
```

Threshold: every tissue ≥ 0.765. Per-tissue calibration size: ≥ 200 samples. If a tissue has < 200 calibration samples, mark "insufficient calibration" and refuse to report a per-tissue interval.

## Inputs

- `predictions`: parquet with columns `(variant_id, tissue, fold, y_true, y_pred, y_lower, y_upper)`.
- `features`: parquet used for the run (for P3 permutation).
- `splits`: JSON manifest of locus_ids per fold.
- `ag_scaler`: pickled scaler with `fit_locus_ids_` attribute.

## Outputs

- One row in `manifests/run_log.md` per PASS:
  ```
  | 2026-MM-DD HH:MM | <git_sha> | sanity_pass | P1..P5 | <pred_path> |
  ```
- On FAIL: one row in `manifests/failed_runs.md` with the failing check ID and offending values; nonzero exit.
- Optional verbose report at `manifests/sanity_{date}_{git_sha}.md`.

## Gotchas

- (empty — populate from failures)

## See Also

- `references/checklist.md` — paste-ready checklist for human review
- `docs/v2_04_statistical_protocols.md §1` — formal definition of P1–P5
- `docs/v2_04 §5` — "do not report a number without sanity"
- `.claude/rules/statistical-safeguards.md` — auto-loaded on edits in `src/stats/**`, `src/cv/**`, `src/conformal/**`
