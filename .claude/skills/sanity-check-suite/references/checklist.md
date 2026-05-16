# Sanity-Check Paste-Ready Checklist

Append a copy of this table to every result-bearing notebook or report. Tick each box before claiming a number.

| ID | Check | Threshold | How | Tick |
|---|---|---|---|---|
| P1 | Locus leakage | zero overlap across folds within ±500kb (transitive closure) | `uv run python -m epispectra.sanity.p1_locus_leakage --splits splits.json` | ☐ |
| P2 | LD-panel concordance | min κ ≥ 0.7 across all fSuSiE loci | `uv run python -m epispectra.sanity.p2_ld_kappa --runs manifests/run_log.md` | ☐ |
| P3 | DFT permutation test | paired Wilcoxon p < 0.01 for F_1 vs permutation null (B=1000) | `uv run python -m epispectra.sanity.p3_dft_perm --features feat.parquet` | ☐ |
| P4 | AG scaler is train-only | scaler.fit_locus_ids_ ⊆ train_locus_ids | `uv run python -m epispectra.sanity.p4_ag_scaling --scaler ag_scaler.pkl --splits splits.json` | ☐ |
| P5 | Mondrian per-tissue coverage | per-tissue cov ≥ 0.765 at α=0.10, ≥ 200 cal samples | `uv run python -m epispectra.sanity.p5_mondrian_coverage --pred pred.parquet` | ☐ |

## Run-all command

```bash
uv run python -m epispectra.sanity --predictions pred.parquet \
    --features feat.parquet --splits splits.json --scaler ag_scaler.pkl
```

Exit code 0 ⇒ all pass; appended to `manifests/run_log.md`.
Exit code ≠ 0 ⇒ first failing check ID is the exit code (1..5); appended to `manifests/failed_runs.md`.

## Interpreting failures

| Exit | Check | First place to look |
|---|---|---|
| 1 | P1 locus leakage | `src/cv/group_kfold.py` — groups argument must be `locus_id`, not `variant_id`. |
| 2 | P2 LD-κ | `src/spectral/fsusie_bridge.py` — ancestry-matched LD panel selection. |
| 3 | P3 DFT perm | `src/features/dft.py` — verify the order: boundary mask 50kb → mean-subtract → Hann → DFT. |
| 4 | P4 AG scaler | `src/features/ag_scaler.py` — `.fit()` must record `fit_locus_ids_`. |
| 5 | P5 Mondrian | `src/conformal/mondrian.py` — verify `groups=tissue` was passed, calibration size per tissue. |

## What "PASS" entitles you to

- Reporting AUPRC / AUROC / coverage for the run.
- Including the result table in `intfiles/phase_{N}_results.md`.
- Promoting the run to `epispectra_data/artifacts/runs/{git_sha}/`.

## What "PASS" does NOT entitle you to

- Skipping the ablation matrix (`.claude/skills/ablation-runner`).
- Claiming "spectral lenses add value" (that is the ablation's job).
- Reporting Bayesian credible-interval semantics for Mondrian intervals (they are frequentist by construction).
