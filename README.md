# EpiSpectra

**Spectral Epigenomics for non-coding variant interpretation — three spectral lenses, conformal uncertainty, CPU-deployable.**

![status](https://img.shields.io/badge/release-v1%20(research%20preview)-blue)
![python](https://img.shields.io/badge/python-%E2%89%A53.11-3776AB?logo=python&logoColor=white)
![deploy](https://img.shields.io/badge/inference-CPU--only-success)
![substrate](https://img.shields.io/badge/substrate-AlphaGenome%200.6.1-orange)
![uncertainty](https://img.shields.io/badge/uncertainty-conformal%20(MAPIE)-9cf)
![license](https://img.shields.io/badge/license-see%20notes-lightgrey)

> EpiSpectra decodes the epigenome around a non-coding variant through **three complementary spectral lenses** — **wavelet** (Daubechies db4 DWT), **Fourier** (DFT), and **graph-Laplacian** (heat kernel) — wraps [AlphaGenome](https://github.com/google-deepmind/alphagenome) predictions with **distribution-free conformal uncertainty**, and runs the whole stack on CPU.

This repository demonstrates the full path end-to-end:

> **A. Train** a variant-effect model on **GM12878 MPRA** ground truth → **B. Apply** the frozen model to **SLE** (Systemic Lupus Erythematosus) **GWAS** variants to produce a prioritized, uncertainty-quantified shortlist.

---

## Table of Contents

- [Why EpiSpectra](#why-epispectra)
- [The Spectral Trinity](#the-spectral-trinity)
- [System architecture (L1–L6)](#system-architecture-l1l6)
- [The A → B workflow](#the-a--b-workflow)
- [Core mathematics, briefly](#core-mathematics-briefly)
- [What the model sees](#what-the-model-sees)
- [Repository structure](#repository-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Statistical rigor & reproducibility](#statistical-rigor--reproducibility)
- [Results](#results)
- [Limitations & roadmap](#limitations--roadmap)
- [Tech stack](#tech-stack)
- [References](#references)
- [Citation & license](#citation--license)

---

## Why EpiSpectra

Most disease-associated variants fall in **non-coding** regions, where interpreting *which* variant is causal and *how* it perturbs regulation remains hard. Sequence models such as AlphaGenome predict allele-specific effects on chromatin, but a single per-bin track does not, by itself, expose:

- *at what spatial scale* a perturbation is concentrated (nucleosome vs. enhancer vs. TAD),
- the *rhythm* (frequency structure) of the surrounding chromatin,
- how an effect *propagates* across the enhancer–promoter contact network, or
- *how confident* we should be in any single prediction.

EpiSpectra's thesis: the epigenome carries information at multiple **scales** and along multiple **geometries**, and **no single basis resolves all of them**. So it applies three classical, $L^2$-self-adjoint spectral decompositions to the same signal, feeds their compact summaries to a gradient-boosted classifier, and certifies every prediction with conformal prediction. The design goal is **biological interpretability with honest uncertainty**, deployable without a GPU at inference time.

---

## The Spectral Trinity

| Lens | Basis | Geometry | What it resolves |
|------|-------|----------|------------------|
| **Wavelet** (db4) | compactly-supported, orthonormal | 1D genomic coordinate | localized, multi-scale spatial-frequency structure |
| **Fourier** (DFT) | sine / cosine | 1D genomic coordinate | global frequency ("rhythm") over a wide window |
| **Graph-Laplacian** | eigenvectors of `L = D − A` | enhancer–promoter contact graph | propagation across non-linear regulatory topology |

The **wavelet lens is dual-source** — it shares one operator (db4 DWT) but decomposes two independent signals:

- **GPW** *(GWAS-Posterior Wavelet)* — DWT of the **SuSiE-RSS posterior** ($\hat{\beta}$ or PIP) over a fine-mapped locus. Disease-specific (via GWAS) and variant-aware (via LD).
- **AGW** *(AlphaGenome Variant-Effect Wavelet)* — DWT of AlphaGenome's **allele-specific effect track** $\delta_m(s)$. Variant-resolved at the sequence level and disease-agnostic.

The two are complementary by construction: GPW carries *statistical* evidence shaped by LD; AGW carries *sequence-derived* allelic chromatin perturbation. They cannot saturate each other's signal.

---

## System architecture (L1–L6)

A deterministic, peer-reviewable **scientific core** (L1–L6) is hard-separated from an optional **usability shell**. The shell (a typed MCP server + agent) is plumbing for non-computational users — **it is not part of the scientific claim**, and the pipeline is fully usable from the CLI without any LLM.

```mermaid
flowchart TB
    subgraph CORE["Scientific core"]
        L1a[L1a SuSiE-RSS fine-mapping]
        L1b[L1b GPW posterior-signal DWT]
        L2a[L2a AlphaGenome substrate]
        L2b[L2b AGW allelic-effect DWT]
        TS[Tier-S AG effect-size scalars]
        L3[L3 DFT Fourier lens]
        L4[L4 Heat-kernel graph lens]
        L5[L5 Gradient boosting + SHAP]
        L6[L6 Mondrian conformal UQ]
        L1a --> L1b --> L5
        L1a --> L5
        L2a --> L2b --> L5
        L2a --> TS --> L5
        L2a --> L3 --> L5
        L2a --> L4 --> L5
        L5 --> L6
    end
    subgraph SHELL["Usability shell (not a novelty claim)"]
        MCP[FastMCP typed tools]
        AGENT[PydanticAI agent]
        KB[Knowledge MCPs: PubMed / KEGG / STRING]
        MCP --> AGENT
        KB --> AGENT
    end
    L6 --> MCP
```

| Layer | Role |
|-------|------|
| **L1a** | SuSiE-RSS fine-mapping → PIP, credible sets, posterior effects (`susieR`) |
| **L1b** | GPW: db4 DWT of the SuSiE posterior signal over the locus |
| **L2a** | AlphaGenome inference → per-bin REF/ALT tracks + Tier-S effect-size scalars |
| **L2b** | AGW: db4 DWT of the allele-specific effect track, modality-adaptive |
| **L3** | DFT Fourier features (8 spectral + 7 boundary-metadata) per epigenomic mark |
| **L4** | Heat-kernel diffusion over the Hi-C enhancer–promoter contact graph |
| **L5** | Gradient-boosted classifier (selectable backend) with SHAP attributions |
| **L6** | MAPIE Mondrian (per-tissue) split conformal prediction |

---

## The A → B workflow

This is the heart of the v1 release: **a model learned from a functional assay (A) is reused, unchanged, to interpret disease GWAS (B)**. Both sides compute the *same feature schema*; B adds disease-specific genetic context (SuSiE-RSS, GPW).

```mermaid
flowchart LR
    subgraph A["A. MPRA training — GM12878"]
        A1[MPRAVarDB ground truth<br/>hg19 to hg38 liftover]
        A2[AlphaGenome precompute<br/>scores + delta tracks]
        A3[Feature assembly<br/>TierS + AGW + DFT + HiC]
        A4[Train + conformal calibrate]
        A1 --> A2 --> A3 --> A4
    end
    A4 --> M[("model + feature_schema.json")]
    subgraph B["B. SLE application — EAS GWAS"]
        B1[SLE GWAS harmonize]
        B2[PLINK2 clump + per-locus LD]
        B3[SuSiE-RSS fine-mapping]
        B4[GPW / AGW + same features]
        B5[predict_proba<br/>prioritized SLE variants]
        B1 --> B2 --> B3 --> B4 --> B5
    end
    M --> B5
```

### A. MPRA training side (GM12878)

Ground truth is the **MPRAVarDB** GM12878 panel (massively parallel reporter assay; active vs. inactive labels). Two models are trained:

- **A-1 — Primary model:** AG Tier-S scores + ENCODE/DFT/Hi-C features. Trained on the full `trainval` set; tested on the full chr8/chr22 holdout.
- **A-2 — AGW-enabled model:** the above **+ AGW** wavelet features. Trained on a balanced `all-positives + 1:1 negatives` subset; evaluated on chr8/chr22 variants that have AGW coverage.

| # | Stage | Script / tool | Output |
|---|-------|---------------|--------|
| 1 | Build ground truth (hg19→hg38 liftover, FDR labels) | `scripts/input/build_ground_truth_mpravardb_crossmap.py` | harmonized MPRAVarDB parquet (chr1–22) |
| 2 | Split by chromosome (chr8+chr22 = test) | `scripts/input/split_ground_truth_parquet_from_universe.py` | `trainval` / `test` universes |
| 3 | Balanced subset (all-pos + 1:1 neg) for AGW | `scripts/input/filter_ground_truth_parquet_from_traintest.py` | `train_allpos_1to1neg` universe |
| 4 | AlphaGenome **scores** + **delta tracks** precompute | `scripts/alphagenome/precompute_alphagenome.py` | scores cache + delta-only Zarr |
| 5 | ENCODE bigWig chromosome baseline (boundary handling) | `scripts/precompute_chrom_baseline.py` | `chrom_baseline.parquet` |
| 6 | DFT features per mark (ATAC, H3K27ac, H3K4me1/3, CTCF) | `scripts/features/precompute_dft_features.py` | DFT feature parquet |
| 7 | AGW wavelet features | `scripts/wavelet/compute_wavelet_features.py` | `agw.parquet` |
| 8 | Assemble full feature table (Tier-S + AGW + DFT + Hi-C) | `scripts/compute_features_for_all_variants.py` | `trainval` / `test` features |
| 9 | Merge train/val/test → single table | `scripts/input/merge_calculatedTrainvalTestParquets2allParquet.py` | `all.features.parquet` |
| 10 | Train + calibrate (A-1 and A-2) | `scripts/train_full_pipeline.py` | model artifact + metrics |

Representative command (assemble features):

```bash
uv run python scripts/compute_features_for_all_variants.py \
  --universe .../alphagenome_track_universes/variants.train_allpos_1to1neg.parquet \
  --tissue GM12878 \
  --track-manifest .../encode/GM12878/track_manifest.tsv \
  --hic .../4dndataportal/GM12878_contact/4DNFIULI6AAA.mcool \
  --scores-cache-root .../ag_scores_cache/alphagenome-0.6.1 \
  --cache-root .../alphagenome_cache/..._delta_only \
  --dft-features-path .../dft_features.GM12878.train_allpos_1to1neg.long.parquet \
  --model-version alphagenome-0.6.1 \
  --out .../features/mpra_gm12878_agw_enabled/trainval.features.parquet
```

Representative command (train, AutoGluon backend):

```bash
uv run python scripts/train_full_pipeline.py \
  --features .../features/mpra_gm12878_primary/all.features.parquet \
  --labels   .../ground_truth.variant_level_anypos.all_chr1_22.parquet \
  --backend autogluon \
  --artifacts-dir artifacts/mpra_gm12878_primary/autogluon \
  --outdir        results/mpra_gm12878_primary/autogluon \
  --alpha-mapie 0.10 --seed 42 --bigwig-modality atac
```

### B. SLE application side (East Asian GWAS)

The frozen model is applied to **SLE GWAS summary statistics** (Wang Y-F et al., 2021; East Asian ancestry; `GCST90011866` / `EFO_0002690`). No labels are needed — B adds disease genetic context (SuSiE-RSS fine-mapping + GPW), recomputes the **same** AlphaGenome/ENCODE features, and runs `predict_proba`.

| # | Stage | Script / tool | Output |
|---|-------|---------------|--------|
| 1 | Harmonize GWAS summary stats | `scripts/ldmatrix/dprocessing_gwasstat2gwasparquet.py` | harmonized GWAS parquet |
| 2 | Prepare PLINK2 clump input | `scripts/ldmatrix/dprocessing_gwasparquet2plink2clump.py` | clump TSV |
| 3 | Clumping (1000G Phase 3 EAS reference) | `plink2 --clump …` | clump leads |
| 4 | Lead → locus mapping | `scripts/ldmatrix/dprocessing_plink2clump2locusmapparquet.py` | `locus_mapping.parquet` |
| 5 | Per-locus LD matrix | `scripts/ldmatrix/dprocessing_locusmapparquet2perlocus_ldmtx.py` | per-locus `.npz` |
| 6 | LD matrix QC (symmetry, condition number) | `scripts/ldmatrix/check_ldmtx_QC.py` | QC report |
| 7 | SuSiE-RSS fine-mapping | `scripts/compute_susie_rss_fits.py` | `fits.parquet` (PIP, CS) |
| 8 | GPW / AGW wavelet features | `scripts/wavelet/compute_wavelet_features.py` | `gpw.parquet`, `agw.parquet` |
| 9 | Precompute AG/ENCODE features → assemble → **apply model** | `precompute_alphagenome.py` → `compute_features_for_all_variants.py` → trained model | **prioritized SLE variants** |

Representative command (SuSiE-RSS fine-mapping):

```bash
PYTHONPATH=src python scripts/compute_susie_rss_fits.py \
  --ld-matrices-dir .../ld_matrices/sle_1000g_eas_mac5_main_non_mhc \
  --panel-label 1000G_Phase3_EAS_SNPOnly_PLINK2 --ancestry EAS \
  --out .../finemap/sle_eas_main_non_mhc/fits.parquet \
  --l-susie 10 --coverage 0.95 --cond-threshold 1e6
```

Representative command (GPW + AGW for SLE):

```bash
PYTHONPATH=. python scripts/wavelet/compute_wavelet_features.py run \
  --finemap-fits .../finemap/sle_eas_main_non_mhc/fits.parquet \
  --ag-cache-root .../alphagenome_cache/..._delta_only \
  --model-version alphagenome-0.6.1 \
  --gpw-out .../wavelet/sle_eas_main_non_mhc/gpw.parquet \
  --agw-out .../wavelet/sle_eas_main_non_mhc/agw.parquet
```

The result is a ranked SLE variant list with calibrated probabilities and per-tissue conformal prediction sets — interpretable variant-by-variant via SHAP over the named feature blocks.

---

## Core mathematics, briefly

Only the essentials. Every symbol below is defined authoritatively in `docs/v3.1_02_mathematical_notation.md`.

### Wavelet lens (shared db4 DWT)

A 1D signal is decomposed into an approximation band and per-scale detail bands:

$$
x \;\xrightarrow{\text{DWT}}\; (cA_J,\; cD_J,\; \dots,\; cD_1), \qquad J = \lfloor \log_2 N \rfloor .
$$

From the detail coefficients we summarize each scale $j$ by its **energy**, **normalized share**, **entropy across scales**, and **dominant scale**:

$$
E_j = \sum_k \lvert cD_j[k]\rvert^2, \qquad
p_j = \frac{E_j}{\sum_{j'} E_{j'}}, \qquad
H = -\sum_j p_j \log_2 p_j, \qquad
j^{*} = \arg\max_j E_j .
$$

At 1 kb bins, scale $j$ corresponds to a wavelength of about $2^{j}$ kb — so $j^{*}$ reads directly as a chromatin scale (e.g. $j^{*}\le 2$ ≈ binding-site disruption; $j^{*}\in\{3,4,5\}$ ≈ enhancer–promoter scale; $j^{*}\ge 7$ ≈ TAD-scale).

- **GPW** runs this on the SuSiE-RSS posterior ($\hat{\beta}$ and PIP), resampled to a fixed grid of $N' = 512$ points per locus (minimum 30 variants).
- **AGW** runs it on the AlphaGenome **allele-specific effect track**:

$$
\delta_m(s) = \log_2\!\bigl(a_m(s) + 1\bigr) - \log_2\!\bigl(r_m(s) + 1\bigr),
$$

for modality $m \in \{\text{RNA},\,\text{ATAC},\,\text{H3K27ac}\}$, where $a_m, r_m$ are the ALT/REF tracks; for contact maps the effect is $\delta_m = a_m - r_m$ (contact frequencies can be negative).

### Fourier lens (DFT)

After mean-subtraction and a Hann window, the one-sided power spectrum is

$$
X_k = \sum_{n=0}^{N-1} x_n\, e^{-i\,2\pi k n / N}, \qquad P_k = \frac{\lvert X_k\rvert^2}{N}.
$$

Eight compact, named summaries are extracted (instead of $N$ raw bins), e.g. **spectral entropy** and the **high/low power ratio**:

$$
F_3 = -\sum_k p_k \log_2 p_k, \qquad
F_7 = \frac{F_1}{F_2 + \varepsilon}, \qquad p_k = \frac{P_k}{\sum_j P_j}.
$$

High-frequency power ($F_1$) indexes fragmented/unstable chromatin; low-frequency power ($F_2$) indexes broad domain organization.

### Graph-Laplacian lens (heat kernel)

On the enhancer–promoter contact graph with Laplacian $L = D - A$, regulatory effects diffuse via the heat kernel, approximated cheaply with a degree-3 Chebyshev polynomial (cost $O(M\lvert E\rvert)$, no dense $\exp$):

$$
K_t = \exp(-tL) = \sum_i e^{-t\lambda_i}\, u_i u_i^{\top}.
$$

A scalar **Dirichlet energy** measures how abruptly the signal varies across the network:

$$
S(x) = x^{\top} L x = \tfrac{1}{2}\sum_{(i,j)\in E} A_{ij}\,(x_i - x_j)^2 .
$$

### Conformal uncertainty (L6)

Using the non-conformity score $s_i = 1 - \hat{f}(X_i)[Y_i]$ and a **per-tissue** (Mondrian) calibration quantile $\hat{q}_g$, split conformal prediction gives a finite-sample marginal coverage guarantee:

$$
\Pr\!\bigl(Y_{\text{test}} \in \mathcal{C}(X_{\text{test}})\bigr) \;\ge\; 1 - \alpha,
$$

with $\alpha = 0.10$ by default (90% coverage). Mondrian grouping defends against the most likely exchangeability break — distribution shift across tissues.

---

## What the model sees

The classifier consumes one **named, fixed-schema** feature vector (~100–200 columns; no PCA/Boruta). Every column is SHAP-interpretable.

| Block | Source | Approx. size | Question it answers |
|-------|--------|--------------|---------------------|
| Tier-S AG scalars | AlphaGenome `score_variant` | 3–40 | "How large is the effect?" |
| L1a SuSiE-RSS | fine-mapping | ~5 | "Is it a credible causal SNP?" |
| L1b GPW | posterior-signal DWT | ~40 | "What is the locus's statistical architecture?" |
| L2b AGW | allelic-effect DWT | 21–84 | "At what spatial scale is chromatin perturbed?" |
| L3 DFT (+boundary) | per-mark Fourier | 15 / mark | "What is the chromatin rhythm?" |
| L4 heat-kernel | Hi-C graph diffusion | ~5 | "How does the effect propagate distally?" |

Missing modalities/scores are emitted as `NaN` and routed natively by the gradient-boosting backend — no imputation bias.

---

## Repository structure

| Path | Contents |
|------|----------|
| `src/epispectra/` | Core library (spectral feature engineering, graph diffusion, training, conformal wrappers) |
| `scripts/input/` | Ground-truth build, chromosome split, balanced subset, parquet merge |
| `scripts/alphagenome/` | `precompute_alphagenome.py` — scores & delta-track caches |
| `scripts/features/` | `precompute_dft_features.py` — Fourier features |
| `scripts/wavelet/` | `compute_wavelet_features.py` — GPW & AGW |
| `scripts/ldmatrix/` | GWAS harmonize → clump → locus map → per-locus LD → QC |
| `scripts/` | `precompute_chrom_baseline.py`, `compute_features_for_all_variants.py`, `compute_susie_rss_fits.py`, `train_full_pipeline.py` |
| `docs/` | Versioned blueprints `v3.1_00`–`v3.1_07` (framework, math, data, protocols, architecture, validation, reproducibility) |
| `epispectra_data/` | `raw/` · `interim/` · `processed/` data tree (git-ignored) |

---

## Installation

EpiSpectra uses a Conda environment for system/R tooling and `uv` for Python dependencies. Inference is CPU-only; AlphaGenome precompute benefits from a GPU.

```bash
# 1. environment (Python, R + susieR, PLINK2, scientific stack)
conda env create -f environment.yaml
conda activate EpiSpectra_env
uv sync

# 2. sanity checks
which plink2
Rscript -e 'library(susieR); packageVersion("susieR")'   # >= 0.12.35
```

Key dependencies: `numpy`, `scipy`, `polars`, `duckdb`, `pyarrow`, `zarr`, `pywavelets`, `lightgbm`, `flaml[automl]`, `catboost`, `autogluon.tabular`, `mapie`, `shap`, `torch`, `torch-geometric`, `cooler`, `pysam`, `pyranges`, `alphagenome`; R `4.4` with `susieR`; `PLINK2`.

> **AlphaGenome** is accessed via DeepMind's API and is for **non-commercial** use; see its license. AlphaGenome outputs are treated as raw log-fold-changes and are **never** sigmoid-transformed.

---

## Usage

A typical end-to-end run follows the two staged tables above. Minimal skeleton:

```bash
# A. train on GM12878 MPRA → produces model + feature_schema.json
uv run python scripts/train_full_pipeline.py --backend autogluon \
  --features results/.../all.features.parquet \
  --labels   .../ground_truth...all_chr1_22.parquet \
  --artifacts-dir artifacts/mpra_gm12878_primary/autogluon \
  --outdir results/mpra_gm12878_primary/autogluon \
  --alpha-mapie 0.10 --seed 42

# B. fine-map SLE GWAS, build matching features, apply the frozen model
PYTHONPATH=src python scripts/compute_susie_rss_fits.py --ancestry EAS ...
uv run python scripts/compute_features_for_all_variants.py --tissue GM12878 ...
# → prioritized SLE variants with calibrated probabilities + conformal sets
```

Backends are selectable via `--backend {autogluon, flaml_lgbm, flaml_catboost}`. All three consume the **identical** feature table and the **identical** GroupKFold split; only the L5 estimator changes.

---

## Statistical rigor & reproducibility

The pipeline encodes the mandatory protocols from `docs/v3.1_04_statistical_protocols.md`:

- **No LD leakage.** 5-fold `GroupKFold` on `locus_id` with ±500 kb transitive closure; **chr8 + chr22 held out entirely** from training, internal CV, and calibration.
- **Ancestry-matched LD.** SuSiE-RSS uses a same-ancestry reference (1000G Phase 3 EAS for the SLE EAS sumstats); condition number and `estimate_s_rss` diagnostics are logged per locus.
- **Honest metrics.** Primary metric **AUPRC** (class-imbalance robust), with AUROC, **ECE**, and **per-tissue Mondrian coverage** as secondaries; bootstrap 95% CIs. (AutoGluon uses ROC-AUC as its internal AutoML search surrogate because not all base learners support average precision during training; AUPRC remains the reporting metric.)
- **DFT discipline.** Hann window + biology-aware boundary padding; high-frequency power validated against a bin-permutation null. Spectral features are treated as **coherent per-mark groups**, never pruned column-by-column.
- **Calibration safety.** Tier-S `quantile` columns are GnomAD-background-ranked and **exempt from z-scoring**; per-modality standardization is fit on the training fold only.
- **Determinism.** Global `SEED = 42`; software versions pinned (`docs/v3.1_07_reproducibility_and_execution.md`); cache keys record the AlphaGenome model version.

---

## Results

> **Validation in progress for v1.** EpiSpectra prioritizes biological interpretability and calibrated uncertainty over leaderboard performance; final held-out numbers and the competitor benchmark are being finalized.

Reported on the **chr8 + chr22** holdout (never seen in training/CV/calibration):

| Model | AUPRC | AUROC | ECE | Coverage @ α=0.10 |
|-------|:-----:|:-----:|:---:|:-----------------:|
| A-1 Primary (scores + ENCODE/DFT/Hi-C) | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
| A-2 AGW-enabled (+ wavelet) | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
| AlphaGenome-scores-only (baseline) | _TBD_ | _TBD_ | _TBD_ | _TBD_ |

The **B/SLE** deliverable is a ranked, calibrated variant table with SHAP attributions per feature block, plus per-tissue conformal prediction sets.

---

## Limitations & roadmap

**Known limitations (v1, honest):**

- Discrimination on the MPRA benchmark is **modest** — non-coding effect prediction is intrinsically hard, and the margin between full-lens and scores-only models is narrow; statistical robustness is an active priority.
- **AlphaGenome modality coverage** constrains biosample choice — only four cell lines (GM12878, HCT116, HepG2, IMR-90) support all four modalities; most tissues are partial.
- The **AGW** wavelet arm is a *drop-candidate* under some leave-one-out ablations; its marginal value over Tier-S effect-size scalars is still being characterized.
- **Single-ancestry** LD only; cross-ancestry fine-mapping would require SuSiEx.
- The MCP/PydanticAI **usability shell is plumbing**, not a validated contribution.
- `fSuSiE` is **permanently out of scope** — it needs individual-level genotype/phenotype matrices unavailable for summary-statistics inputs.

**Roadmap:** hyperparameter-frozen ablation harness for SHAP-stable lens attribution → competitor benchmark (CADD, Sei, AlphaGenome standalone) on ClinVar non-coding (2-star+, chr8/chr22, cluster bootstrap + Holm–Bonferroni) → batched Chebyshev diffusion speedup → manuscript submission.

---

## Tech stack

| Area | Tools |
|------|-------|
| Data & I/O | Polars, DuckDB, PyArrow, Zarr, `uv` |
| Spectral / ML | PyWavelets, SciPy FFT, LightGBM, FLAML, CatBoost, AutoGluon, SHAP |
| Uncertainty | MAPIE (Mondrian split conformal) |
| Genetics / genomics | AlphaGenome, `susieR` (R 4.4), PLINK2, cooler, pysam, pyranges |
| Graph | PyTorch, PyTorch Geometric (sparse Laplacian + Chebyshev) |
| Shell (optional) | FastMCP, PydanticAI, FastAPI, Docker |

---

## References

Core methods and data this work builds on (non-exhaustive):

- **AlphaGenome** — Google DeepMind. Sequence-to-function variant-effect substrate. https://github.com/google-deepmind/alphagenome
- **SuSiE / SuSiE-RSS** — Wang, Sarkar, Carbonetto, Stephens (2020), *J. R. Statist. Soc. B*; `susieR`. https://github.com/stephenslab/susieR
- **fSuSiE** — Denault et al. (2025), functional SuSiE (referenced; *out of scope* here).
- **essHi-C** — spectral analysis of Hi-C compartments, *Bioinformatics* (2021).
- **MAPIE** — distribution-free conformal prediction. https://github.com/scikit-learn-contrib/MAPIE
- **MPRAVarDB** — MPRA variant ground truth. https://mpravardb.rc.ufl.edu/
- **SLE GWAS** — Wang Y-F et al. (2021), East Asian SLE meta-analysis (`GCST90011866`).
- **LD-leakage caution** — Mostafavi et al. (2023), on cross-validation leakage in variant prediction.

---

## Citation & license

If you use EpiSpectra, please cite:

```bibtex
@software{epispectra2026,
  title  = {EpiSpectra: Spectral Epigenomics for Non-coding Variant Interpretation},
  author = {Gerard},
  year   = {2026},
  note   = {v1 research preview},
  url    = {https://github.com/<your-org>/EpiSpectra}
}
```

**License.** Code license: _to be selected_ (e.g. MIT). Note that the **AlphaGenome** model/API carries DeepMind's **non-commercial** terms, and third-party data (ENCODE, 4DN, 1000 Genomes, MPRAVarDB, GWAS Catalog) retain their respective licenses.

---

<sub>EpiSpectra v1 (research preview). Demonstrated path: <b>A.</b> GM12878 MPRA training → <b>B.</b> SLE (EAS) GWAS application. The framework is disease- and biosample-general; SLE is the worked example for this release. Built around versioned blueprints in <code>docs/</code>.</sub>

## EpiSpectra v2: optional several-signal fine-mapping

`finemap.method: susie_rss` (Linux and WSL2, with R and susieR) needs one LD file per locus,
`<finemap.ld_dir>/<locus_id>.npz`, with `variant_id` (a string array) and `r` (`float32`, the
signed correlations of the ALT allele counts in the same order). `epispectra run --dry-run`
lists the loci. See [design/v2/susie_rss.md](design/v2/susie_rss.md).

## License

Copyright 2026 Gerard Han

EpiSpectra is licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE) for details.
