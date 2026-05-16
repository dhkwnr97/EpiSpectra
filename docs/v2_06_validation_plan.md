# 06 — Validation Plan

**Purpose of this file.** Define the experiments that test EpiSpectra's claims, the risks that could falsify them, and the decision criteria that distinguish "publishable result" from "honest negative finding". Every claim in `00_README.md §4` is traceable to an experiment here.

---

## 1. What Must Be Tested

The four claims in `00_README.md §4` translate into the following testable propositions:

| Claim | Testable proposition | Experiment |
|-------|----------------------|------------|
| C1. Three spectral lenses unify | Each lens contributes non-redundant predictive signal | Ablation A2, A3, A4 |
| C2. Empirical contribution per lens | Removing any lens lowers AUPRC by $\ge 1\%$ on held-out chromosomes | Ablation A2–A4, bootstrap CI |
| C3. Distribution-free conformal UQ | Per-tissue empirical coverage $\ge 0.85 \cdot (1 - \alpha)$ across all tissues | Ablation A1, Mondrian audit |
| C4. CPU-deployable MCP delivery | End-to-end inference latency on CPU $\le 5\,\mathrm{s}$ per variant after warm cache | System benchmark (§4) |

---

## 2. Reduced Ablation Matrix (6 configurations × 5 CV folds = 30 runs)

| ID | Configuration | Tests | Expected $\Delta$AUPRC vs A0 | Interpretation if observed |
|----|---------------|-------|-------------------------------|----------------------------|
| **A0** | Full v3: AlphaGenome + fSuSiE + DFT + heat + LightGBM + Mondrian CP | Upper bound | — | Reference |
| A1 | A0 − Conformal (point predictions only) | UQ contribution | coverage drops; AUPRC unchanged | Confirms UQ is independent of point accuracy |
| A2 | A0 − fSuSiE (wavelet lens) | Wavelet necessity | $-2\%$ to $-5\%$ | If observed: wavelet adds non-redundant signal |
| A3 | A0 − DFT (Fourier lens) | Fourier necessity | $-1\%$ to $-4\%$ | If observed: rhythm captures something other lenses don't |
| A4 | A0 − heat kernel (graph lens) | Graph-spectral necessity | $-1\%$ to $-3\%$ | If observed: distal propagation matters |
| A5 | A0 with TabPFN-Wide replacing LightGBM | Classifier choice | $\sim 0\%$ to $+1\%$ | Documents that LightGBM is a fair representative |

### 2.1 Acceptance and falsification criteria per ablation

- **A2, A3, A4 each contribute $\ge 2\%$ AUPRC** $\Rightarrow$ spectral-trinity claim (C1, C2) is **empirically supported**.
- **Any one of A2/A3/A4 contributes $< 1\%$** $\Rightarrow$ report honestly. Reframe in the manuscript: that lens is *complementary on some tissues / diseases but redundant on others*. This is a **finding**, not a failure; publish it.
- **A1 coverage gap.** A0 should maintain per-tissue coverage $\ge 0.85 \cdot (1 - \alpha)$; A1 (no CP) by construction has no guarantee. The gap demonstrates the value of the CP layer.

### 2.2 Statistical rigor for the ablation

- Each row is averaged over 5 locus-stratified CV folds (`04 §3.1`).
- Bootstrap 95 % confidence intervals on $\Delta$AUPRC ($B = 1000$ resamples, stratified by tissue).
- Paired comparisons across folds (A0 vs A_k on identical folds), not unpaired t-tests.
- Multiple-testing correction across the 5 ablation contrasts (Bonferroni; conservative for $k=5$ contrasts).

---

## 3. Validation Case Studies (Disease-Anchored Demonstrations)

### 3.1 Cellular senescence (proliferating vs. oncogene-induced senescence, OIS)

| Item | Value |
|------|-------|
| Primary data | GSE130306 (Sati 2020) Hi-C + ChIP-seq in IMR-90 |
| Ground truth | SAHF-associated loci identified in the original study |
| Hypothesis | DFT $F_1$ (high-frequency power) is elevated in OIS vs proliferating |
| Falsifier | If $F_1$ does not separate OIS from proliferating after BH-FDR (P4), the "instability rhythm" interpretation fails — report it |
| Status if falsified | The framework still works as a generic VEP for non-coding variants; senescence becomes a separate paper |

### 3.2 Alzheimer's disease (cortex tissue)

| Item | Value |
|------|-------|
| Primary GWAS | Bellenguez 2022 (`GCST90027158`), European ancestry |
| Tissue tracks | ENCODE brain cortex ATAC, H3K27ac, H3K9ac |
| mQTL | GoDMC blood (T1, public) as starter; ROSMAP DLPFC if T3 access is obtained |
| Validation set | AD-fine-mapped variants with $\mathrm{PIP} > 0.5$ in the Bellenguez 2022 credible sets |
| Hypothesis | EpiSpectra recovers the top-PIP variant of each credible set with higher rank than AlphaGenome alone |

### 3.3 Held-out ClinVar non-coding benchmark

- Test set: ClinVar non-coding variants with two-star or higher review status, drawn from chr8 + chr22 only.
- Comparator: AlphaGenome standalone, CADD, DeepSEA (if reproducible at time of writing).
- Primary metric: AUPRC. Secondary: per-tissue Mondrian coverage at $\alpha = 0.10$.

---

## 4. System-Level Benchmarks

| Benchmark | Target | Measurement |
|-----------|--------|-------------|
| Cold-cache latency per variant (single tissue, single modality set) | $\le 60\,\mathrm{s}$ | wall clock |
| Warm-cache latency per variant | $\le 5\,\mathrm{s}$ | wall clock; AlphaGenome cached |
| Memory peak (lab server, 88 CPU) | $\le 32\,\mathrm{GB}$ resident | `/usr/bin/time -v` |
| Cache hit rate after 1000 variants | $\ge 0.95$ | (variants reusing cache) / (total) |
| ONNX inference latency on RTX 2070S (8 GB) | $\le 200\,\mathrm{ms}$ per variant | per-batch microbenchmark |

---

## 5. Risk Matrix

| Risk | Likelihood | Impact | Mitigation |
|------|-----------|--------|------------|
| DFT 8 features do not generalize across diseases | Medium | Medium | Test on senescence + AD + (extension) cancer; if disease-specific, frame as "context-aware spectral signature" |
| Fourier window choice (1 Mb) over- or under-resolves | Medium | Low | Multi-scale ablation at 500 kb, 1 Mb, 2 Mb; LightGBM selects via SHAP |
| AlphaGenome API rate limits | Medium | High | Pre-compute everything in Month 1; cache to Zarr; ~10,000 variants × 1 inference is tractable on Colab Pro A100 |
| E-P contact graph unavailable for target tissue | Medium | Medium | Fall back to 4DN consortium average; document tissue mismatch in supplementary |
| PydanticAI shell visible to reviewers as added complexity | Low | Low | Manuscript hard-separates shell from novelty claim (`05 §5`) |
| "Why not Caduceus / Evo2 ensemble?" reviewer concern | Medium | Low | Cite *Nat Commun* 2025 benchmark showing no consistent foundation-model ensembling benefit at deployment cost |
| fSuSiE non-convergence on tissues with sparse mQTL | Low | Medium | Fall back to SuSiE-RSS on sumstats; document |
| Conformal coverage fails under tissue distribution shift | Low | Medium | Mondrian CP per `04 §1 P1`; document failure cases honestly |
| Senescence "high-freq instability" hypothesis fails | Medium | Low | Becomes a documented finding; reframe as method-general, not senescence-specific |
| FLAML selects suboptimal HP under class imbalance | Low | Low | A5 compares FLAML vs default LightGBM; use `metric="ap"` and `eval_method="cv"` |
| LD reference mismatch produces spurious credible sets | Medium | High | Same-ancestry LD; condition-number check on $R$ (P2 in `04`) |
| Liftover (hg19→hg38) loses some GWAS sumstats variants | Medium | Low | Standard chain file; failures logged in `manifests/liftover_failures.tsv` |

---

## 6. Decision Criteria — When to Stop, Refine, or Pivot

| Outcome | Decision |
|---------|----------|
| A0 outperforms A2/A3/A4 ablations by $\ge 2\%$ AUPRC each, and coverage holds per tissue | **Submit manuscript.** All four claims supported. |
| One lens contributes $< 1\%$, others succeed | **Refine, then submit.** Reframe that lens as conditionally useful; possibly drop from default pipeline. |
| Two or more lenses contribute $< 1\%$ each | **Refine ablation and re-think framing.** The "spectral trinity" claim may need to weaken to "spectral pair" + complementary feature group. |
| Per-tissue coverage fails (< 0.85·(1−α)) on > 1/3 of tissues | **Re-engineer CP.** Try locally weighted CP or conformal training. Hold submission. |
| AlphaGenome standalone matches A0 within $1\%$ AUPRC | **Re-think contribution.** Either the lenses are redundant with AlphaGenome's internal representations on this benchmark, or the benchmark is too easy. Try a harder benchmark (e.g. rare-disease non-coding ClinVar). |

---

## 7. Reproducibility of the Validation

Every number reported in the manuscript is reproducible by:

1. Following the data collection in `03_data_sources.md`.
2. Pinning the software versions in `07_reproducibility_and_execution.md`.
3. Running the splits and Mondrian protocol in `04_statistical_protocols.md`.
4. Reproducing the ablation table in this file.

The `manifests/` folder (`03 §11.5`) carries every external input version; the `artifacts/` folder carries every trained model. The combination is sufficient to regenerate every figure in the paper.

---

## 8. Cross-Reference Map

| If you need… | Go to |
|---------------|-------|
| Hyperparameter defaults for A0 | `04_statistical_protocols.md §2` |
| Per-layer specifications | `05_system_architecture.md §2` |
| Software pins and seeds | `07_reproducibility_and_execution.md` |
| Mathematical formulations of $F_1, \ldots, F_8$ | `02_mathematical_notation.md §4` |

---

*Next: `07_reproducibility_and_execution.md` for software pins, random seeds, hardware notes, the 6-month timeline, and the Week-1 quickstart.*
