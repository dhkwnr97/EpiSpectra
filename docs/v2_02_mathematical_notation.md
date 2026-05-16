# 02 — Mathematical Notation (Authoritative)

**Purpose of this file.** Define every symbol, formula, and convention used in EpiSpectra. Downstream files reference these definitions and must not redefine them. Where the prior draft contained a minor normalization inconsistency in the Fourier section, this file presents the corrected version; deviations from the corrected convention must be flagged explicitly.

---

## 1. Indices, Sets, and Global Conventions

| Symbol | Meaning | Notes |
|--------|---------|-------|
| $v$ | candidate non-coding variant | $\mathrm{locus}(v) \in \mathbb{Z}_{\ge 0}$ is its genomic coordinate (1-based) |
| $p$ | tissue / cell-type index | $p \in \{1, \ldots, T\}$, $T$ = total tissues |
| $s$ | genomic coordinate (continuous, base-pair) | used inside fSuSiE functional formulation |
| $N$ | number of bins in the DFT window | default $N = 1000$ (1 kb bin × 1 Mb window) |
| $n$ | bin index inside the DFT window | $n \in \{0, 1, \ldots, N-1\}$ |
| $k$ | DFT frequency index | $k \in \{0, 1, \ldots, N-1\}$ |
| $G = (V, E)$ | enhancer–promoter (E-P) contact graph | $|V| = n_G$, weighted adjacency $A \in \mathbb{R}_{\ge 0}^{n_G \times n_G}$ |
| $D$ | diagonal degree matrix of $G$ | $D_{ii} = \sum_j A_{ij}$ |
| $L$ | combinatorial graph Laplacian | $L = D - A$, symmetric positive semidefinite (PSD) |
| $(\lambda_i, u_i)$ | eigenpair of $L$ | $0 = \lambda_1 \le \lambda_2 \le \cdots \le \lambda_{n_G}$ |
| $\mathbb{R}, \mathbb{Z}$ | reals, integers | standard |
| $\log, \log_2$ | natural log, base-2 log | base-2 used only in spectral entropy $F_3$ |

**Conventions adopted throughout:**

- Vectors are column vectors. $x^\top$ denotes transpose.
- All probabilities are real-valued in $[0,1]$; $p_k$ never denotes a tissue index.
- "Bin" always means a 1 kb genomic interval unless stated otherwise.
- $|S|$ denotes set cardinality.

---

## 2. fSuSiE (Wavelet Lens)

| Symbol | Meaning |
|--------|---------|
| $y(s)$ | molecular phenotype (e.g. methylation, H3K9ac) as a function of genomic coordinate $s$ |
| $\psi$ | mother wavelet — Daubechies db4 by default in fSuSiE |
| $\psi_{j,k}(s) = 2^{j/2}\,\psi(2^{j} s - k)$ | wavelet basis function at scale $j$, translation $k$ |
| $\theta_{j,k}$ | wavelet coefficient |
| $\beta(s) = \sum_{j,k} \theta_{j,k}\,\psi_{j,k}(s)$ | functional effect, represented in the wavelet domain |
| $L_{\mathrm{SuSiE}}$ | number of single-effect components | default $L_{\mathrm{SuSiE}} = 10$ (standard SuSiE default) |
| $\mathrm{PIP}_i$ | posterior inclusion probability for SNP $i$ across the $L_{\mathrm{SuSiE}}$ single-effect components | $\mathrm{PIP}_i \in [0, 1]$ |
| $\mathrm{CS}_\alpha$ | credible set at coverage $\alpha$ | default $\alpha = 0.95$ |
| $\hat{\theta}_{j,k}$ | posterior mean of $\theta_{j,k}$ | scalarized per scale $j$ as a feature |

> **Note on $L$ overloading.** Throughout EpiSpectra, $L$ alone denotes the graph Laplacian. The SuSiE-internal "number of single effects" is written $L_{\mathrm{SuSiE}}$ to avoid collision.

---

## 3. Fourier Lens (DFT)

### 3.1 Input signal

Let $x \in \mathbb{R}^{N}$ be the binned epigenomic signal in a 1 Mb window centered on $\mathrm{locus}(v)$, with $N = 1000$ default bins at 1 kb resolution. Choice of signal modality (ATAC, H3K27ac, methylation level) is a hyperparameter; the same DFT pipeline applies independently to each.

### 3.2 Pre-processing (mandatory order)

1. **Boundary exclusion.** Bins within 50 kb of the window edge are masked or zero-padded; never used as informative bins.
2. **Mean subtraction.** Replace $x_n \leftarrow x_n - \bar{x}$ where $\bar{x} = (1/N)\sum_n x_n$. This sets $X_0 = 0$ analytically and eliminates DC bias.
3. **Hann window.** Multiply by $w_n = \tfrac{1}{2}\bigl[1 - \cos(2\pi n / (N-1))\bigr]$. The window reduces spectral leakage at finite-window edges.
4. **DFT.**

$$
X_k \;=\; \sum_{n=0}^{N-1} (w_n x_n)\, e^{-i\,2\pi k n / N}, \qquad k = 0, 1, \ldots, N-1.
$$

### 3.3 Power spectrum (corrected normalization)

Define the (one-sided) power spectrum on positive frequencies only:

$$
P_k \;=\; \frac{|X_k|^2}{N}, \qquad k = 1, 2, \ldots, \lfloor N/2 \rfloor.
$$

Under this normalization, $\sum_{k=1}^{\lfloor N/2 \rfloor} P_k$ is proportional to the signal **energy** of the mean-subtracted, windowed sequence — not its variance, contrary to a common shorthand. The proportionality constant depends on the Hann-window energy gain $\sum_n w_n^2 / N \approx 0.375$ and on the symmetry of $|X_k|$; for downstream features we only require *consistent* normalization across variants, which this convention guarantees.

The probability mass function on frequencies is

$$
p_k \;=\; \frac{P_k}{\sum_{j=1}^{\lfloor N/2 \rfloor} P_j}, \qquad \sum_k p_k = 1.
$$

> **Edge case.** If $x$ is constant (rare but possible for an unexpressed locus in a particular tissue), all $X_k = 0$ for $k \ge 1$ after mean subtraction. The features $F_3, F_5, F_6, F_8$ are then undefined; the implementation must emit a sentinel value (e.g., `NaN`) so that downstream LightGBM can route via missing-value handling rather than ingesting spurious zeros.

---

## 4. DFT Feature Definitions (Authoritative — 8 features)

Define $\bar{F} = \sum_{k=1}^{\lfloor N/2 \rfloor} k\, p_k$ (mean frequency index, weighted by $p_k$).

| # | Feature symbol | Formula | Domain |
|---|----------------|---------|--------|
| 1 | $F_1$ — high-frequency power | $F_1 = \sum_{k > k^*} P_k$ | $\bigl[0,\,\sum_k P_k\bigr]$ |
| 2 | $F_2$ — low-frequency power | $F_2 = \sum_{k \le k^*} P_k$ | $\bigl[0,\,\sum_k P_k\bigr]$ |
| 3 | $F_3$ — spectral entropy | $F_3 = -\sum_{k=1}^{\lfloor N/2 \rfloor} p_k \log_2 p_k$ | $\bigl[0,\,\log_2(\lfloor N/2 \rfloor)\bigr]$ |
| 4 | $F_4$ — peak frequency | $F_4 = \arg\max_{k}\, P_k$ | $\{1, \ldots, \lfloor N/2 \rfloor\}$ |
| 5 | $F_5$ — spectral bandwidth | $F_5 = \sqrt{\sum_k p_k\,(k - \bar{F})^2}$ | $\mathbb{R}_{\ge 0}$ |
| 6 | $F_6$ — spectral slope | $F_6 = $ ordinary-least-squares slope of $\log P_k$ vs. $\log k$ over $k \in \{1, \ldots, \lfloor N/2 \rfloor\}$ | typically $[-3, 0]$ for chromatin |
| 7 | $F_7$ — high/low ratio | $F_7 = F_1 / (F_2 + \varepsilon),\ \varepsilon = 10^{-9}$ | $\mathbb{R}_{\ge 0}$ |
| 8 | $F_8$ — spectral kurtosis (excess) | $F_8 = \dfrac{\sum_k p_k\,(k - \bar{F})^4}{F_5^{\,4}} - 3$ | $\mathbb{R}$ |

**Cutoff hyperparameter $k^*$.** Default $k^* = \lfloor N/4 \rfloor$, corresponding to wavelength $= N/k^* = 4$ bins $= 4$ kb at the 1 kb bin resolution. This boundary separates supranucleosomal (low-freq) from sub-supranucleosomal (high-freq) scales. $k^*$ is tunable; FLAML can sweep it as part of the feature pipeline.

**Units note.** $F_3$ is in bits. $F_6$ is dimensionless (slope of log-log). $F_4, F_5$ are in "frequency-index units"; multiply by $1/N$ kb$^{-1}$ to recover physical inverse-wavelength units.

---

## 5. Graph-Spectral Lens (Heat Kernel)

### 5.1 Heat kernel

For diffusion time $t > 0$:

$$
K_t \;=\; \exp(-tL) \;=\; \sum_{i=1}^{n_G} \exp(-t\lambda_i)\,u_i u_i^\top.
$$

$K_t$ is symmetric, positive semidefinite, and entrywise non-negative (Perron–Frobenius style argument for $L = D - A$ with non-negative $A$ would need care; we use $K_t$ only as a smoothing operator and do not exploit non-negativity).

### 5.2 Chebyshev polynomial approximation (working implementation)

Direct computation of $\exp(-tL)$ scales as $O(n_G^3)$. We use a truncated Chebyshev expansion of order $M$:

$$
K_t \cdot x \;\approx\; \sum_{m=0}^{M} c_m(t)\, T_m(\tilde{L})\, x, \qquad \tilde{L} \;=\; \frac{2L}{\lambda_{\max}} \;-\; I,
$$

where $T_m$ is the $m$-th Chebyshev polynomial of the first kind and the rescaling places $\mathrm{spec}(\tilde{L}) \subseteq [-1, 1]$ (Chebyshev's stability region). Default $M = 3$. The coefficients $c_m(t)$ are computed by quadrature against $T_m$ on $[-1, 1]$.

Cost: $O(M \cdot |E|)$ per application, sparse-matrix–vector multiplies only.

### 5.3 Graph Dirichlet energy (auxiliary scalar)

$$
S(x) \;=\; x^\top L x \;=\; \tfrac{1}{2} \sum_{(i,j) \in E} A_{ij}\,(x_i - x_j)^2.
$$

**Interpretation.** $S$ is the quadratic form of $L$. Large $S$ indicates that the signal $x$ varies abruptly across edges of high weight (sharp regulatory discontinuity around the variant); small $S$ indicates smooth propagation. $S$ is invariant to graph re-labelling and is dimensionally consistent with $\|x\|^2$ in units of $A$.

### 5.4 Output features from L4

- A 2-hop and 3-hop smoothed AlphaGenome score vector (one entry per node within 3 hops of $\mathrm{locus}(v)$).
- Scalar Dirichlet energy $S(x)$ for the AlphaGenome score vector.
- Local clustering coefficient at the variant's node (graph-topological, auxiliary).

---

## 6. Conformal Prediction (MAPIE)

| Symbol | Meaning | Default |
|--------|---------|---------|
| $\alpha$ | target miscoverage rate | $\alpha = 0.10$ (90 % coverage) |
| $n_\mathrm{cal}$ | calibration set size | $\ge 1000$ for stable empirical quantile; $\ge 200$ per group for Mondrian |
| $s_i = 1 - \hat{f}(X_i)[Y_i]$ | non-conformity score for classification | $\hat{f}$ = trained LightGBM probability output |
| $\hat{q}$ | empirical quantile of calibration scores | $\hat{q} = \bigl\lceil (n_\mathrm{cal} + 1)(1 - \alpha) \bigr\rceil / n_\mathrm{cal}$-th order statistic of $\{s_i\}$ |
| $\mathcal{C}(X)$ | prediction set | $\mathcal{C}(X) = \{y : 1 - \hat{f}(X)[y] \le \hat{q}\}$ |

**Finite-sample marginal coverage guarantee.** Under exchangeability of $(X_1, Y_1), \ldots, (X_{n_\mathrm{cal}}, Y_\mathrm{cal}), (X_\mathrm{test}, Y_\mathrm{test})$:

$$
\Pr\bigl(Y_\mathrm{test} \in \mathcal{C}(X_\mathrm{test})\bigr) \;\ge\; 1 - \alpha.
$$

The exchangeability assumption is the one most likely to fail in tissue-stratified data; mitigation via Mondrian (group-conditional) CP is specified in `04_statistical_protocols.md §Pitfall P1`.

---

## 7. Cross-Reference Map

| If you need… | Go to |
|---------------|-------|
| Biological motivation for each lens | `01_spectral_framework.md` |
| Statistical pitfalls and required mitigations (P1–P5) | `04_statistical_protocols.md` |
| Hyperparameter defaults (operational) | `04_statistical_protocols.md §Hyperparameter Defaults` |
| Where each symbol surfaces in the running system | `05_system_architecture.md` |
| Ablation tests targeting each lens | `06_validation_plan.md` |

---

*Next: `03_data_sources.md` for the open-source database inventory and the raw-data directory schema (you will collect manually).*
