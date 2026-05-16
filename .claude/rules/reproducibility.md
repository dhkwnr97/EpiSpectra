---
description: "Reproducibility manifest rules: pinned versions, random seeds, hardware notes. Applied broadly across src, scripts, tests."
paths:
  - "src/**"
  - "scripts/**"
  - "tests/**"
  - "manifests/**"
  - "pyproject.toml"
---

# Reproducibility Manifest

<!-- last_reviewed: 2026-05-16 · owner: @user · update_when: pyproject.toml changes, hardware changes, docs/v2_07_reproducibility_and_execution.md is revised -->

Source of truth: `docs/v2_07_reproducibility_and_execution.md`.

## Package versions

Authoritative pins live in `pyproject.toml` + `uv.lock`. Critical pins:

| Package | Pin | Why |
|---|---|---|
| Python | `>=3.11` | f-string features, typing.Self |
| numpy | `1.26.x` | scipy.fft compatibility |
| scipy | `1.13.x` | DFT + sparse linalg |
| polars | `>=1.0` | stable LazyFrame API |
| duckdb | `>=1.0` | stable SQL surface |
| zarr | `>=2.18` | tensor cache |
| lightgbm | `4.5.x` | SHAP compatibility |
| flaml[automl] | `>=2.3` | zero-shot HPO + average_precision metric |
| mapie | `1.0.x` or `1.3.x` | **breaking API change vs 0.x** — pin one |
| shap | `>=0.46` | TreeExplainer |
| pytorch | `>=2.4` | torch_geometric 2.6 compatibility |
| torch-geometric | `>=2.6` | ChebConv |
| pydantic-ai | `>=0.0.14` | typed agent shell |
| fastmcp | `>=0.4` | MCP server framework |
| pydantic | `>=2.7` | v2 schema |
| pyranges | `>=1.0` | genomic interval ops |
| pysam | `>=0.22` | VCF / BAM |
| cooler | `>=0.10` | Hi-C mcool |
| R | `4.4.x` | required by susieR |
| susieR | `>=0.12.35` | fSuSiE |

`pip-tools` workflow: `uv lock` regenerates `uv.lock` deterministically. Commit both files together.

## Global random seed (set at every entry point)

```python
import os, random
import numpy as np
import torch

SEED = 42

def set_global_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    # Optional: torch.use_deterministic_algorithms(True) where supported
```

- LightGBM: `LGBMClassifier(random_state=SEED)`
- FLAML: `AutoML().fit(..., seed=SEED)`
- FLAML's parallel search has residual non-determinism; log it in `manifests/run_log.md` and don't pretend otherwise.

## Manifest files (every run logs here)

| File | Contents |
|---|---|
| `manifests/data_versions.yaml` | Pinned download dates, accessions, model versions (per `docs/v2_03 §11.2`) |
| `manifests/checksums.sha256` | SHA256 of every raw file + Zarr store |
| `manifests/run_log.md` | Per-run record: timestamp, seed, FLAML config, P1-P5 results, per-tissue Mondrian coverage |
| `manifests/failed_runs.md` | Entries for runs failing P1-P5 (NOT counted as results) |
| `manifests/liftover_failures.tsv` | Variants dropped during hg19→hg38 |
| `manifests/r_versions.txt` | `sessionInfo()` output capturing R + susieR versions |

## Manifest line format (`run_log.md`)

```yaml
- timestamp: 2026-05-16T14:32:01Z
  seed: 42
  flaml_best_config: {n_estimators: 500, learning_rate: 0.043, ...}
  flaml_best_loss: 0.187
  P1_locus_leak: PASS (min_distance_kb=523)
  P2_ld_panel: PASS (panel=UKB_EUR, n_ref=337000, kappa=0)
  P3_f1_perm: {cortex: PASS (p=0.003), liver: FAIL (p=0.42 → F1 dropped)}
  P4_no_p_as_significance: N/A (no per-feature p reported)
  P5_ag_standardization: PASS (train-only flag set)
  P1_mondrian_coverage: {cortex: 0.89, liver: 0.91, heart: 0.81, ..., min: 0.81}
  artifacts: [artifacts/lightgbm_final.txt, artifacts/mapie_calibrator.pkl]
```

## Hardware profiles

| Profile | Spec | Use |
|---|---|---|
| Workstation GPU | RTX 2070S 8GB | AlphaGenome inference batch ≤ 4; torch-geometric ops |
| Lab server | 88 CPU, 256 GB RAM | FLAML `n_jobs=80` (leave 8 for OS), DuckDB queries, fSuSiE in R |
| Colab Pro A100 40GB | Cloud | AlphaGenome bulk pre-compute, batch ≤ 32 |

## When adding a dependency

1. Use `uv add <pkg>` — prompts via `ask` permission per `settings.json`.
2. Verify it does not conflict with critical pins above.
3. Commit `pyproject.toml` **and** `uv.lock` together.
4. Note the rationale in the commit message: "added <pkg> @ <ver> for <purpose>".

## Continuous reproducibility audit

| Item | Cadence |
|---|---|
| `uv lock` diff vs committed | weekly |
| SHA256 of new Zarr cache entries | after every AlphaGenome batch |
| AlphaGenome `model_version` in cache key | every inference |
| Per-tissue Mondrian coverage | every CV run |
| Liftover failures | every ingest |
