# 01 — Spectral Framework: The Mathematical Heart of EpiSpectra

> *"Biological data → biological wisdom via mathematical decryption."*

**Purpose of this file.** Establish the conceptual unity of EpiSpectra's three spectral lenses. This file gives the theoretical justification a reviewer needs to accept that the composition of methods is mathematically motivated, not architecturally improvised. Symbols and formulas defined here are restated authoritatively in `02_mathematical_notation.md` — do not redefine them downstream.

---

## 1. Central Thesis

The epigenome around a candidate non-coding variant carries information at multiple **scales** and along multiple **geometries**. **No single basis can resolve all of them.** EpiSpectra's central thesis is that three classical spectral decompositions, applied to the same epigenomic signal, expose three different aspects of regulatory biology:

| Lens | Basis | Geometry | Aspect resolved |
|------|-------|----------|-----------------|
| Wavelet | compact support (e.g. Daubechies db4) | 1D genomic coordinate | localized multi-scale spatial-frequency joint resolution |
| Fourier | sine/cosine | 1D genomic coordinate | global frequency (rhythm) over a wide window |
| Graph-Laplacian | eigenvectors of $L = D - A$ | enhancer–promoter contact graph | propagation across non-linear regulatory topology |

All three are spectral decompositions under **L²-self-adjoint operators**. The composition is principled, not arbitrary.

---

## 2. Lens 1 — Wavelet Basis (Localized Spatial-Frequency Joint Resolution)

### 2.1 What it sees
Multi-scale localized co-occurrence of methylation and H3K9ac signal around a candidate variant. Captures methylation-LD-like structure at multiple resolutions simultaneously — something the Fourier basis (no spatial localization) and the graph basis (no scale hierarchy on a 1D coordinate) cannot do.

### 2.2 Operator
Discrete wavelet transform (DWT) on spatial molecular phenotypes $y(s)$ where $s$ is the genomic coordinate:

$$
y(s) \;=\; \sum_{j,k} \theta_{j,k}\,\psi_{j,k}(s), \qquad \psi_{j,k}(s) = 2^{j/2}\,\psi(2^{j}s - k)
$$

where $\psi$ is the mother wavelet (Daubechies db4 by default in fSuSiE).

### 2.3 Instantiation: fSuSiE / mfSuSiE
We use **fSuSiE** (functional Sum of Single Effects; Denault et al., bioRxiv Aug 2025 – Nov 2025) as the working implementation. fSuSiE provides credible sets with posterior inclusion probabilities (PIPs) directly from raw mQTL + H3K9ac data, validated on Alzheimer's disease (AD) risk loci.

### 2.4 Output features for the downstream classifier
- Posterior inclusion probability (PIP) per variant
- Credible-set size $|CS_\alpha|$ at coverage $\alpha = 0.95$
- Wavelet-domain effect size $\hat{\theta}_{j,k}$ (summarized to scalar effects per scale)

---

## 3. Lens 2 — Fourier Basis (Global Frequency / "Rhythm")

### 3.1 What it sees
The **rhythm** of chromatin across a wide context window. High-frequency power signals fragmented, unstable chromatin — a documented hallmark of cellular senescence (SAHF, Senescence-Associated Heterochromatin Foci, formation; Sati 2020 *Mol Cell*; KDM4 *Adv Sci* 2025).

### 3.2 Operator
1D Discrete Fourier Transform (DFT) applied to a 1 kb-binned epigenomic signal over a 1 Mb window centered on the candidate variant:

$$
X_k \;=\; \sum_{n=0}^{N-1} x_n \, e^{-i\,2\pi k n / N}, \qquad k = 0, 1, \ldots, N-1
$$

with $N = 1000$ by default (1 kb resolution × 1 Mb window).

### 3.3 Where the parsimony lives
Instead of using all $N{=}1000$ raw frequency components (which would be unidentifiable on typical sample sizes), we extract **8 spectral summary statistics** that are dimensionally tiny but capture the relevant biology:

| # | Feature | Biological meaning |
|---|---------|--------------------|
| 1 | High-freq power $\sum_{k > k^*}|X_k|^2$ | Local instability, fragmentation |
| 2 | Low-freq power $\sum_{k \le k^*}|X_k|^2$ | Broad domain organization |
| 3 | Spectral entropy $-\sum_k p_k \log p_k$ | Disorder vs structure |
| 4 | Peak frequency $\arg\max_k\|X_k\|^2$ | Dominant repeat scale (nucleosomal / supranucleosomal) |
| 5 | Spectral bandwidth | Width of dominant peak |
| 6 | Spectral slope (log-log fit) | Self-similar / fractal-like organization |
| 7 | Ratio high/low power | Senescence-vs-proliferation candidate signature |
| 8 | Spectral kurtosis | Concentration of power |

Exact formulas are in `02_mathematical_notation.md §DFT Feature Definitions`.

### 3.4 Why this is principled, not exotic
- **Nucleosomal periodicity** (~147 bp wrap, ~200 bp spacing, ~10 bp helical) is established chromatin biology; ATAC-seq fragment-size periodicity is standard QC (Buenrostro 2013; Greenleaf 2022).
- **Wavelet on ATAC-seq peaks** (bioRxiv 2019) and **Fourier on Hi-C compartments** (essHi-C, *Bioinformatics* 2021) are published precedents.
- EpiSpectra **applies a well-validated spectral technique to a new question** (non-coding variant interpretation), not inventing exotic math.

---

## 4. Lens 3 — Graph-Spectral Basis (Heat Kernel on Contact Graph)

### 4.1 What it sees
**Propagation of regulatory effects** across the enhancer–promoter (E-P) contact graph. Directly targets AlphaGenome's documented weakness on **distal regulatory elements** beyond its receptive-field-effective range.

### 4.2 Operator: heat kernel
Let $G = (V, E)$ be the E-P contact graph (Hi-C derived), $A$ its weighted adjacency, $D$ the diagonal degree matrix, and $L = D - A$ the combinatorial Laplacian. The heat kernel is

$$
K_t \;=\; \exp(-tL) \;=\; \sum_i \exp(-t\lambda_i)\,u_i u_i^\top
$$

where $(\lambda_i, u_i)$ are the eigenpairs of $L$.

### 4.3 Computational realization
Computing $\exp(-tL)$ explicitly is $O(n^3)$ and infeasible for genome-scale graphs. We use a **degree-3 Chebyshev polynomial approximation** in PyTorch Geometric:

$$
K_t \cdot x \;\approx\; \sum_{m=0}^{M} c_m(t)\, T_m(\tilde{L})\, x, \qquad M=3,\quad \tilde{L} = \tfrac{2L}{\lambda_{\max}} - I
$$

so that $\tilde{L}$ has spectrum in $[-1, 1]$ (required for Chebyshev stability). This is $O(M \cdot |E|)$ per application — orders of magnitude cheaper than the full matrix exponential.

### 4.4 Auxiliary scalar: graph Dirichlet energy
A single smoothness score complements the propagated features:

$$
S(x) \;=\; x^\top L x \;=\; \tfrac{1}{2}\sum_{(i,j) \in E} A_{ij}\,(x_i - x_j)^2
$$

- High $S$ → abrupt local discontinuity in the regulatory network around the variant.
- Low $S$ → harmonious propagation.

### 4.5 Output features
- Smoothed AlphaGenome scores propagated 2–3 hops on the contact graph
- Scalar smoothness $S$
- Local clustering coefficient of the variant's contact node (auxiliary)

---

## 5. Why the Three Lenses Unify (Reviewer Answer)

A reviewer who asks *"why these three methods and not five?"* gets a clean answer:

1. **All three are spectral decompositions** of the epigenomic signal under L²-self-adjoint operators (wavelet basis, Fourier basis, Laplacian eigenbasis).
2. **Each resolves an aspect the others cannot:**
   - Wavelet: localized + multi-scale on 1D coordinate.
   - Fourier: global frequency over a wide window.
   - Graph-Laplacian: topology of the non-linear regulatory contact graph.
3. **The composition is mathematically motivated**, not architecturally improvised: there is no fourth canonical L²-self-adjoint decomposition over the same data that would add a non-redundant aspect at the scale of interest.

This unification is, to the authors' knowledge, **the first formulation of "Spectral Epigenomics" as a coherent paradigm** for non-coding variant interpretation. Individual lenses are well-precedented; their composition under one paradigm is the contribution.

---

## 6. What This File Did Not Specify (Pointers)

| Concern | Where it lives |
|---------|---------------|
| Exact formulas for the 8 DFT features (with ranges) | `02_mathematical_notation.md §4 DFT Feature Definitions` |
| Open-source databases needed and raw-data schema | `03_data_sources.md` |
| Statistical pitfalls (spectral leakage, LD mismatch, exchangeability) | `04_statistical_protocols.md §1 Pitfalls P1–P5` |
| How the four feature groups feed L5 (LightGBM) | `05_system_architecture.md §2 Scientific Core` |
| Ablation per lens (A2 wavelet / A3 Fourier / A4 heat) | `06_validation_plan.md §2 Reduced Ablation Matrix` |

---

*Next: `02_mathematical_notation.md` for authoritative symbols and feature formulas.*
