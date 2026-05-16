# 07 — Reproducibility & Execution

**Purpose of this file.** Make every result regeneratable by a third party with only the data described in `03_data_sources.md` and the software listed here. This file is the lab-bench checklist for one researcher executing the full 6-month plan.

---

## 1. Software Versions (Pin Exactly)

| Package | Version | Purpose |
|---------|---------|---------|
| Python | $\ge$ 3.11 | Base runtime |
| numpy | 1.26.x | Array primitives |
| scipy | 1.13.x | DFT, sparse linalg |
| polars | $\ge$ 1.0 | Tabular processing |
| duckdb | $\ge$ 1.0 | SQL query engine over Parquet |
| pyarrow | $\ge$ 16 | Parquet I/O |
| zarr | $\ge$ 2.18 | Tensor cache for AlphaGenome outputs |
| lightgbm | 4.5.x | Composed classifier (L5) |
| flaml[automl] | $\ge$ 2.3 | HPO automation around LightGBM |
| mapie | 1.0.x or 1.3.x | Conformal prediction (L6) — note breaking API change vs 0.x |
| shap | $\ge$ 0.46 | TreeExplainer for SHAP attributions |
| pytorch | $\ge$ 2.4 | Tensor backend for L4 |
| torch-geometric | $\ge$ 2.6 | Sparse Laplacian + Chebyshev |
| pydantic-ai | $\ge$ 0.0.14 | Typed agent shell |
| fastmcp | $\ge$ 0.4 | MCP server framework |
| fastapi | $\ge$ 0.110 | HTTP transport |
| pydantic | $\ge$ 2.7 | Schema validation |
| R | 4.4.x | Required by fSuSiE |
| susieR | $\ge$ 0.12.35 | fSuSiE implementation |
| reticulate | latest | R ↔ Python bridge |
| pyranges | $\ge$ 1.0 | Genomic interval operations |
| pysam | $\ge$ 0.22 | VCF / BAM access |
| cooler | $\ge$ 0.10 | Hi-C `.mcool` access |

Pin via `pip freeze > requirements.lock.txt` and check in to the repo. The `pip-tools` workflow (`pip-compile`) is recommended.

---

## 2. Random Seeds (Set Globally Before Every Run)

```python
import os, random
import numpy as np
import torch

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
os.environ["PYTHONHASHSEED"] = str(SEED)
```

- **LightGBM:** `random_state=42` on the `LGBMClassifier` constructor.
- **FLAML:** `seed=42` to `AutoML.fit()`.
- **PyTorch:** seeds above + `torch.use_deterministic_algorithms(True)` where supported.
- **FLAML internal parallel search** has stochastic scheduling that does not fully seed. Document any residual non-determinism in `manifests/run_log.md`.

---

## 3. Hardware Profiles

| Profile | Spec | EpiSpectra usage |
|---------|------|------------------|
| Workstation GPU | NVIDIA RTX 2070S, 8 GB | AlphaGenome inference batch size $\le 4$; PyTorch Geometric Laplacian ops |
| Lab server | 88 CPU, 256 GB RAM (typical) | FLAML `n_jobs=80`, DuckDB query, fSuSiE in R |
| Cloud (optional) | Colab Pro A100, 40 GB | AlphaGenome inference batch size up to 32 for bulk pre-compute |

Notes:

- **L2 (AlphaGenome) is the GPU bottleneck.** Pre-compute on Colab Pro A100 in Month 1; cache to Zarr; all subsequent work is CPU.
- **L4 (heat kernel)** is CPU-friendly at $M = 3$ Chebyshev order; GPU offers no meaningful speedup for typical $|V| < 10^5$.
- **L5 (LightGBM)** trains in minutes on the lab server; ONNX export is single-threaded but fast.

---

## 4. Six-Month Timeline (Compressed)

| Month | Milestone | Deliverable | Hardware |
|-------|-----------|-------------|----------|
| **M1** | Data + substrate | Polars + DuckDB pipeline; AlphaGenome pre-compute for ~10,000 candidate variants (senescence loci from GSE130306 + AD loci from Bellenguez 2022); Zarr cache populated | Colab Pro A100 + Lab CPU |
| **M2** | Three spectral lenses | (a) fSuSiE on mQTL + H3K9ac; (b) DFT features at 1 Mb scale; (c) E-P graph + Chebyshev heat kernel | Lab server (88 CPU) + RTX 2070S |
| **M3** | Classifier + UQ | LightGBM with grouped features (FLAML-tuned); MAPIE split CP wrapper; CV with non-exchangeability check; Mondrian per-tissue coverage audit | RTX 2070S |
| **M4** | Ablation (6 configs × 5 folds = 30 runs) | A0 full · A1 −CP · A2 −fSuSiE · A3 −DFT · A4 −heat · A5 +TabPFN-Wide | Lab + Colab |
| **M5** | Shell layer | FastMCP server with 7 typed tools; PydanticAI agent with typed schemas; PubMed/KEGG/STRING MCP integration; FastAPI + Docker | Lab |
| **M6** | Validation + paper | Senescence (proliferating vs OIS) + AD locus case studies; ClinVar held-out benchmark; ONNX export; manuscript draft | Lab |

---

## 5. Week 1 Quickstart Checklist

| Day | Task | Output |
|-----|------|--------|
| 1 | Set up Conda env; `pip install -r requirements.lock.txt`; `pip install "flaml[automl]"` | Working Python env |
| 1 | 3-line smoke test: `flaml.default.LGBMClassifier` on toy 200-sample dataset; confirm `best_config` output and SHAP compatibility | Smoke-test log |
| 2 | Download minimal starter set (`03 §13`): ClinVar, GSE130306, ENCODE IMR-90 ATAC + H3K27ac, GENCODE v45, gnomAD chr1 | ~17 GB on disk under `epispectra_data/raw/` |
| 2 | Run AlphaGenome on 100 test variants across 3 tissues; confirm cache schema in Zarr | First entries in `interim/zarr/alphagenome_cache/` |
| 3 | Install fSuSiE (R 4.4 + `susieR`) + `reticulate` Python bridge; reproduce one of Denault's AD locus credible sets | Reproduced credible set printed |
| 4 | Implement the 8 DFT summary statistics in NumPy/SciPy; validate on synthetic periodic signals (sine, sawtooth, 1/f noise) | `dft_features.py` unit-tested |
| 5 | Set up PyTorch Geometric; build one E-P contact graph from a public Hi-C; compute heat kernel on 10 nodes | `heat_kernel.py` smoke-passed |
| 6 | Read core references: AlphaGenome (*Nature* 2026), fSuSiE (Denault, bioRxiv Aug 2025), essHi-C (*Bioinformatics* 2021), MAPIE 1.x docs | Notes in lab journal |
| 7 | Skeleton PydanticAI agent with one MCP tool stub (`score_variant`); confirm typed-output contract round-trips | Working stub agent |

---

## 6. Three-Line Smoke Test (Day 1)

```python
from flaml import AutoML
from sklearn.datasets import make_classification
X, y = make_classification(n_samples=200, n_features=20, weights=[0.9, 0.1], random_state=42)
automl = AutoML()
automl.fit(X, y, task="classification", estimator_list=["lgbm"], time_budget=30, metric="ap", seed=42)
print(automl.best_config, automl.best_loss)
```

Expected: a printed config dict and a numeric loss; no exception. If `import flaml` fails, the `flaml[automl]` extras were not installed.

---

## 7. Continuous Reproducibility Audit

| Item | Cadence | Tool |
|------|---------|------|
| `pip freeze` diff vs `requirements.lock.txt` | weekly | `pip-audit` + manual diff |
| SHA256 of every Zarr cache entry | after every batch | `sha256sum` $\to$ `manifests/checksums.sha256` |
| AlphaGenome model version | every inference | recorded in cache key |
| Per-tissue Mondrian coverage | every CV run | logged to `manifests/run_log.md` |
| Liftover failures (hg19 $\to$ hg38) | every ingest | `manifests/liftover_failures.tsv` |

---

## 8. Cross-Reference Map

| If you need… | Go to |
|---------------|-------|
| What data to download | `03_data_sources.md` |
| The split protocol | `04_statistical_protocols.md §3` |
| The ablation table to reproduce | `06_validation_plan.md §2` |
| The full layer-by-layer system | `05_system_architecture.md` |

---

*End of blueprint. Return to `00_README.md` for the document map.*
