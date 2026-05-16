# 04 — Statistical Protocols

**Purpose of this file.** Document the statistical hazards specific to EpiSpectra's composed pipeline and the **mandatory mitigations** that any reviewer is entitled to expect. This file also fixes the authoritative hyperparameter defaults and the data-splitting protocol. Deviating from any item here without explicit ablation evidence is a methodological defect.

---

## 1. Statistical Pitfalls (P1–P5) — Mandatory Mitigations

### P1. Conformal-Prediction Exchangeability Violation

**The hazard.** Standard split conformal prediction (CP) assumes that the calibration pairs $(X_i, Y_i)_{i=1}^{n_\mathrm{cal}}$ and the test pair $(X_\mathrm{test}, Y_\mathrm{test})$ are **exchangeable**. In EpiSpectra, candidate variants are stratified by tissue, disease, and locus density. Tissue is the most likely exchangeability-breaker because epigenomic feature distributions differ markedly across tissues.

**Consequence if ignored.** Marginal coverage may still appear close to $1 - \alpha$, while conditional coverage on specific tissues drops well below it. A reviewer reproducing the result on a single tissue will observe the failure.

**Required mitigation — Mondrian (group-conditional) CP.**

Let $G$ partition the data into groups (here, one group per tissue). For each group $g$, compute its own calibration quantile

$$
\hat{q}_g \;=\; \Bigl\lceil (n_{\mathrm{cal}, g} + 1)(1 - \alpha) \Bigr\rceil \big/ n_{\mathrm{cal}, g}\text{-th order statistic of } \{s_i : i \in g\},
$$

requiring $n_{\mathrm{cal}, g} \ge 200$ for every group. Use $\hat{q}_g$ at test time according to the test variant's group.

**Acceptance criterion.** Report per-tissue empirical coverage on the held-out chromosomes. If any tissue's coverage falls below $0.85 \cdot (1 - \alpha)$ (e.g. below $0.765$ at $\alpha = 0.10$), declare the failure in the manuscript and discuss it as a limitation; do not silently re-tune $\alpha$.

---

### P2. SuSiE LD Reference-Panel Mismatch

**The hazard.** fSuSiE (and SuSiE in general) requires a linkage-disequilibrium (LD) matrix $R$ that is consistent with the GWAS summary-statistics used. If the sumstats come from a European-ancestry meta-analysis but $R$ is computed from a different ancestry (or a small reference panel), the eigenstructure of $R$ no longer matches the sumstats covariance, and SuSiE returns **spurious credible sets** with arbitrarily concentrated PIPs.

**Required mitigation.**

1. Use a same-ancestry LD reference (e.g. UK Biobank European LD blocks for Bellenguez 2022 sumstats).
2. For cross-ancestry analyses use **SuSiEx**, not vanilla fSuSiE.
3. Sanity-check $R$ before fitting:
   - $\lambda_{\max}(R)$ should be of order $\sqrt{n_\mathrm{ref}}$ for a well-conditioned $n_\mathrm{ref} \times n_\mathrm{ref}$ correlation matrix; if much larger, suspect duplicated samples or population structure.
   - If $R$ is ill-conditioned (condition number $> 10^6$), regularize: $R \leftarrow R + \kappa I$ with $\kappa = 10^{-3}$. Record $\kappa$ in the manifest.

**Acceptance criterion.** Report the LD reference panel, its $n_\mathrm{ref}$, and any regularization $\kappa$ alongside every credible set.

---

### P3. DFT Spectral Leakage and Binning Artifacts

**The hazard.** A finite, abruptly-truncated signal contains discontinuities at the window edges. The DFT spreads ("leaks") these edge discontinuities across all frequencies, manufacturing spurious high-frequency energy. A second hazard is that the choice of 1 kb binning can imprint its own periodicity into the high-frequency band ($k \to N/2$).

**Required mitigation.**

1. **Hann window applied before DFT.** Multiplication by $w_n = \tfrac{1}{2}\bigl[1 - \cos(2\pi n / (N-1))\bigr]$ tapers the edges and reduces side-lobe energy by approximately $-31\,\mathrm{dB}$ relative to the rectangular window.
2. **Boundary exclusion.** Bins within 50 kb (= 50 bins) of the window edge are zero-padded or masked, not used as informative bins.
3. **Permutation test for $F_1$ (high-freq power).** Recompute $F_1$ on a random permutation of the bin order. If the permuted $F_1$ is not significantly smaller than the original (paired test across variants, $p < 0.01$), the signal is binning-artifact-driven, not real chromatin rhythm.

**Acceptance criterion.** Permutation distribution of $F_1$ must shift toward zero with $p < 0.01$; otherwise drop $F_1$ from the feature set for that tissue.

---

### P4. Multiple Testing Across Spectral Features

**The hazard.** Eight DFT features (`02 §4`) × many variants × many tissues creates a large family of comparisons. Reporting per-feature p-values without correction inflates false positives.

**Required mitigation.**

1. If reporting per-feature p-values (e.g. in supplementary), apply Benjamini–Hochberg (BH) FDR control across **all** features × variants × tissues simultaneously, target FDR $= 0.05$.
2. **SHAP values are not p-values.** $|\mathrm{SHAP}|$ measures contribution to a single prediction; it does not test a null hypothesis. Do not phrase SHAP rankings as significance claims in the manuscript.
3. The principled output of EpiSpectra is the **conformal prediction set**, not per-feature p-values. Frame the contribution that way.

**Acceptance criterion.** Manuscript text never equates "high SHAP" with "statistically significant".

---

### P5. AlphaGenome Score Scale and Calibration

**The hazard.** AlphaGenome outputs are **modality-specific log-fold-changes (logFC)**, not probabilities. Applying a sigmoid, treating them as calibrated risks, or averaging across modalities without per-modality standardization yields nonsense.

**Required mitigation.**

1. Pass raw AlphaGenome logFC values to the LightGBM feature vector. Do **not** apply $\sigma(x) = 1/(1 + e^{-x})$.
2. When discussing "the AlphaGenome score" in the manuscript or PydanticAI agent output, **always name the modality** (e.g. "AlphaGenome RNA-seq logFC for variant $v$ in cortex").
3. Standardize per-modality (z-score) **only** within the training fold; apply the saved mean/std to calibration and test folds to avoid information leakage.

**Acceptance criterion.** Every reported AlphaGenome score in the manuscript is qualified by modality and tissue.

---

## 2. Authoritative Hyperparameter Defaults

> **Do not change defaults without an explicit ablation entry in `06_validation_plan.md`.**

| Layer | Parameter | Default | Rationale |
|-------|-----------|---------|-----------|
| **fSuSiE** | $L_{\mathrm{SuSiE}}$ (number of single effects) | 10 | Standard SuSiE default; over-specifying is safe |
| fSuSiE | Wavelet family | Daubechies db4 | Denault 2025 default; smooth, compactly supported |
| fSuSiE | Credible-set coverage $\alpha$ | 0.95 | Standard |
| **AlphaGenome** | Window size | 1 Mb | API default; matches DFT window |
| AlphaGenome | Modalities used | RNA-seq, ATAC, H3K27ac, contact | Top-4 informative per ablation |
| **DFT** | $N$ (window in bins) | 1000 (= 1 Mb at 1 kb) | Multi-scale variants 500, 2000 in supplement |
| DFT | Bin width | 1 kb | Matches AlphaGenome resolution |
| DFT | Window function | Hann | Reduces leakage (P3) |
| DFT | High-freq cutoff $k^*$ | $\lfloor N/4 \rfloor$ (= 4 kb wavelength) | Boundary at nucleosomal scale; tunable via FLAML |
| DFT | DC handling | mean-subtraction before DFT | Sets $X_0 = 0$ |
| **Heat kernel** | $t$ (diffusion time) | 1.0 | Ablate in `06 §A4` |
| Heat kernel | Chebyshev order $M$ | 3 | Accuracy/cost trade-off; <1% relative error on test graphs |
| **LightGBM** (via FLAML) | `time_budget` | 120 s | Sufficient for ~5K features |
| LightGBM | Metric for FLAML | `average_precision` | Robust to class imbalance |
| LightGBM | Boosting type | `gbdt` | Stable; `dart` ablated in supplement |
| LightGBM | Max depth | FLAML-tuned (suggest range [4, 12]) | — |
| LightGBM | `min_data_in_leaf` | FLAML-tuned (suggest range [20, 200]) | — |
| **MAPIE** | $\alpha$ (miscoverage) | 0.10 (= 90 % coverage) | Convention |
| MAPIE | Method | `score` (split CP) | Simplest finite-sample valid CP |
| MAPIE | $n_\mathrm{cal}$ | $\ge 1000$ marginally; $\ge 200$ per group | Quantile stability |
| MAPIE | Grouping for Mondrian | tissue | Addresses P1 |
| **Cross-validation** | Scheme | 5-fold, locus-stratified | Avoids LD leakage (see §3) |
| CV | `sklearn` class | `GroupKFold` | with `locus_id` as group label |

---

## 3. Data Splitting Protocol (Mandatory)

Three nested splits are required: **training**, **calibration**, and **test**. Each addresses a different failure mode.

### 3.1 Locus-stratified 5-fold cross-validation (for training and HPO inside FLAML)

- Define a locus as a $\pm 500$ kb window around each candidate variant.
- Two variants whose loci overlap belong to the **same fold** (transitive closure on overlap).
- Implement with `sklearn.model_selection.GroupKFold(n_splits=5)`, passing the locus-ID list as `groups`.
- **Forbidden:** plain `KFold` or random shuffling. Linkage disequilibrium (LD) and shared epigenomic context propagate signal between train and test if loci are mixed across folds, inflating reported AUROC by an estimated 2–10 percentage points (Mostafavi et al., 2023).

### 3.2 Chromosome holdout (for final test reporting)

- Hold out **chr8 and chr22 entirely** from all training, all FLAML internal CV, and all MAPIE calibration.
- Report final metrics (AUROC, AUPRC, calibration error, Mondrian per-tissue coverage) on this chromosome holdout only.
- Rationale: LD blocks do not cross chromosomes → guaranteed independence from the training set even under unmodeled epigenomic correlation. chr8 and chr22 together provide a moderate variant count without dominating the genome.

### 3.3 Conformal calibration set (for MAPIE)

- Must come from the **same distribution as the test set** (same tissues, same disease contexts, same ancestry). The most reliable way to ensure this is to **partition the chromosome-holdout set** into a calibration half and a test half, stratified by tissue.
- Size requirement: $n_\mathrm{cal} \ge 1000$ marginally; $n_{\mathrm{cal}, g} \ge 200$ per tissue group (for Mondrian).
- If chr8+chr22 do not yield enough calibration variants for some rare tissue, expand the holdout to chr8+chr18+chr22, but **never** dip into training chromosomes for calibration.

### 3.4 Visual summary of the three nested splits

```
All variants
├─ Training set (chr 1–7, 9–17, 19–21, X, Y)
│   └─ GroupKFold(5) over locus_id
│       └─ FLAML internal CV ↔ LightGBM HPO
└─ Holdout (chr 8, 22)
    ├─ Calibration half  (n_cal ≥ 1000, tissue-stratified)
    │   └─ MAPIE Mondrian quantile q̂_g per tissue
    └─ Test half
        └─ Final AUROC, AUPRC, coverage, ECE
```

---

## 4. Class Imbalance and Evaluation Metrics

- **Pathogenic vs. benign non-coding variants** are typically imbalanced (~1 : 5 to 1 : 50 depending on ClinVar filter strictness).
- Primary metric: **AUPRC** (Average Precision, AP). Reported alongside AUROC for cross-paper comparability.
- Secondary metrics: Expected Calibration Error (ECE) before and after MAPIE; coverage of the conformal prediction set per tissue (P1).
- Bootstrap 95 % confidence intervals over the test-half variants (B = 1000 resamples within tissue strata).

---

## 5. Sanity Checks Before Reporting Results

Before any results are recorded as a manuscript number, all of the following must pass and be logged:

1. **Locus leakage check.** For each test variant, the nearest training variant on the same chromosome must be $\ge 500$ kb away. If any are closer, the GroupKFold definition is broken.
2. **LD reference panel match.** The LD panel ancestry matches the GWAS sumstats ancestry; $\lambda_{\max}(R)$ and $\kappa$ logged (P2).
3. **DFT permutation test for $F_1$** passed (P3).
4. **Per-modality AlphaGenome standardization** parameters were fit on training only (P5).
5. **Per-tissue Mondrian coverage** computed and reported (P1).

A run that fails any check is logged in `manifests/failed_runs.md` with the failing check name; it is not reported as a result.

---

## 6. Cross-Reference Map

| If you need… | Go to |
|---------------|-------|
| Symbol definitions for $\alpha$, $\hat{q}$, $L$, etc. | `02_mathematical_notation.md` |
| Data sources for the splits | `03_data_sources.md` |
| Ablation experiments that test these defaults | `06_validation_plan.md` |
| Software pins for `mapie`, `flaml`, `lightgbm` | `07_reproducibility_and_execution.md §Software versions` |

---

*Next: `05_system_architecture.md` for the scientific core and usability shell, with a mermaid diagram of the full data flow.*
