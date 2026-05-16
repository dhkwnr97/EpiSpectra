---
description: "Mandatory statistical safeguards (P1-P5) for any code touching CV, conformal prediction, or feature scaling. Authoritative for src/stats, src/cv, src/conformal, src/features."
paths:
  - "src/stats/**"
  - "src/cv/**"
  - "src/conformal/**"
  - "src/features/**"
  - "tests/test_stats*"
  - "tests/test_cv*"
  - "tests/test_conformal*"
---

# Statistical Safeguards (P1–P5) — Mandatory

<!-- last_reviewed: 2026-05-16 · owner: @user · update_when: docs/v2_04_statistical_protocols.md is revised, or a new pitfall surfaces in failed_runs.md -->

Source of truth: `docs/v2_04_statistical_protocols.md`. This file is the **operational summary** to load on every edit in the scoped paths. When in doubt, re-read the blueprint.

## P1 — Conformal Prediction Exchangeability (Mondrian CP)

| Item | Rule |
|---|---|
| Do | Use `mapie.MapieClassifier` with **per-tissue grouping** for split conformal. |
| Don't | Use plain split CP across tissues. Exchangeability across tissues fails almost always. |
| Min group size | `n_cal,g ≥ 200` per tissue. Expand holdout to chr8+chr18+chr22 if a tissue is undersampled; never dip into training chromosomes. |
| Acceptance | Per-tissue empirical coverage ≥ `0.85·(1−α)`. At α=0.10 → ≥ **0.765**. |
| On failure | Log to `manifests/failed_runs.md`. Document the failure in the manuscript. **Do not silently re-tune α.** |

## P2 — SuSiE LD Reference-Panel Mismatch

| Item | Rule |
|---|---|
| Do | Same-ancestry LD reference (UK Biobank European for Bellenguez 2022). |
| Cross-ancestry | Use **SuSiEx**, not vanilla fSuSiE. |
| Sanity | `λ_max(R)` of order `√n_ref`; condition number `cond(R) ≤ 1e6`. |
| Regularize | If ill-conditioned, `R ← R + κI`, `κ = 1e-3`. Log `κ` in every credible-set output. |
| Log | Panel name, `n_ref`, `κ` alongside every credible set. |

## P3 — DFT Spectral Leakage and Binning Artifacts

Mandatory pre-processing order in code:

```python
# Order is non-negotiable
x = mask_boundary(x, kbp=50)        # zero or NaN within 50kb of edge
x = x - x.mean()                     # mean-subtract → X_0 = 0
x = hann_window(x)                   # taper edges
X = np.fft.fft(x)                    # DFT
```

| Item | Rule |
|---|---|
| Bin width | 1 kb (matches AlphaGenome resolution) |
| Window N | 1000 (= 1 Mb); multi-scale ablation at 500 / 2000 in supplement |
| Cutoff `k*` | `N/4` (= 4 kb wavelength) by default; FLAML may tune |
| Permutation test for F1 | Recompute F1 on a random permutation of bin order. Paired Wilcoxon across variants must give `p < 0.01`; else **drop F1 for that tissue**. |

## P4 — Multiple Testing Across Spectral Features

| Item | Rule |
|---|---|
| Per-feature p-values | If reported, apply **BH-FDR at 0.05** across (features × variants × tissues) simultaneously. |
| SHAP magnitudes | Are **not** p-values. Never phrase `|SHAP|` as significance in manuscript or agent output. |
| Primary output | The Mondrian conformal **prediction set**, not per-feature p-values. |

## P5 — AlphaGenome Score Scale and Calibration

| Item | Rule |
|---|---|
| Pass to LightGBM | Raw log-fold-change values. |
| Don't | Apply `sigmoid` or treat as calibrated risk. |
| Standardization | Per-modality z-score; **fit `mean`, `std` on training fold only**, save to `artifacts/standardizer.pkl`, apply to calibration + test. |
| In any output | "AlphaGenome score" must be qualified by modality and tissue ("AlphaGenome RNA-seq logFC in cortex"). |

## Pre-result Sanity Checklist (mandatory)

Before any number is reported as a result, the following **all must pass** and be logged to `manifests/run_log.md`:

| # | Check | Pass criterion |
|---|---|---|
| 1 | Locus leakage | Nearest test→train distance ≥ 500 kb on same chromosome |
| 2 | LD reference panel | Ancestry match + `κ` logged |
| 3 | DFT F1 permutation | Paired Wilcoxon `p < 0.01` per tissue |
| 4 | AlphaGenome standardization | Fit on training fold only (flag set) |
| 5 | Mondrian per-tissue coverage | Computed and reported |

Failure of any check → entry in `manifests/failed_runs.md`, **not** in results. Invoke the `sanity-check-suite` skill for the canonical implementation.

## Splitting protocol (also enforced in `src/cv/`)

- **Training**: chr1–7, 9–17, 19–21, X, Y, with `GroupKFold(n_splits=5)` on `locus_id` (= ±500 kb window around each variant; transitive closure on overlap).
- **Holdout**: chr8 + chr22 entirely. Stratify holdout into **calibration half** and **test half** by tissue.
- **Forbidden**: plain `KFold`, random shuffle, or any leakage from chr8/chr22 into training (including FLAML internal CV).

## Cross-reference

- `docs/v2_04_statistical_protocols.md §1` for full pitfall write-ups
- `docs/v2_04 §3` for the split protocol
- `.claude/skills/sanity-check-suite/SKILL.md` for the implementation
