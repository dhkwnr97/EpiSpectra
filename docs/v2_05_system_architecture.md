# 05 — System Architecture

**Purpose of this file.** Specify the running system: the six layers $L_1$–$L_6$ of the scientific core (deterministic, peer-reviewable, novelty-bearing) and the usability shell (UX layer, NOT a novelty claim, hard-separated). Diagrams are rendered with Mermaid so they remain token-efficient and machine-readable. Every layer's input, operation, and output is specified by reference to the symbols in `02_mathematical_notation.md`.

---

## 1. Top-Level System Map

```mermaid
flowchart TB
    subgraph CORE["SCIENTIFIC CORE — deterministic, novelty-bearing"]
        direction TB
        IN[Input: VCF row + tissue + disease context]
        L1[L1 fSuSiE on tissue mQTL + H3K9ac<br/>WAVELET lens]
        L2[L2 AlphaGenome inference, Zarr-cached<br/>multimodal substrate]
        L3[L3 DFT spectral features, 1 Mb window<br/>FOURIER lens]
        L4[L4 Heat kernel on E-P contact graph<br/>GRAPH-SPECTRAL lens]
        L5[L5 FLAML → LightGBM composed classifier]
        L6[L6 MAPIE Mondrian split conformal prediction]
        OUT[Output: prediction set, coverage, SHAP per group]

        IN --> L1
        IN --> L2
        L2 --> L3
        L2 --> L4
        L1 --> L5
        L2 --> L5
        L3 --> L5
        L4 --> L5
        L5 --> L6
        L6 --> OUT
    end

    subgraph SHELL["USABILITY SHELL — UX layer, NOT novelty"]
        direction TB
        MCP[FastMCP server: 7 typed tools]
        AG[PydanticAI agent: typed schemas, BYO-API-key]
        KMCP[Knowledge MCPs: PubMed / KEGG / STRING]
        TRANS[FastAPI + Docker transport]
    end

    OUT --> MCP
    MCP --> AG
    KMCP --> AG
    AG --> USER[Researcher / non-computational user]
    TRANS -.- MCP
```

---

## 2. Scientific Core — Layer-by-Layer Specification

### 2.1 L1 — fSuSiE (Wavelet Lens)

| Field | Specification |
|-------|---------------|
| Input | Tissue mQTL sumstats + H3K9ac peaks at the candidate locus |
| Operator | fSuSiE (functional Sum of Single Effects), Daubechies db4 wavelet basis |
| Hyperparameters | $L_{\mathrm{SuSiE}} = 10$, $\alpha = 0.95$ for credible sets (see `04 §2`) |
| Implementation bridge | R `susieR` + functional extension via `reticulate` Python bridge |
| Outputs (passed to L5) | Per-variant PIP, $\|CS_{0.95}\|$ (credible-set size), wavelet-domain scalar effects per scale |
| Failure mode | Non-convergence on sparse mQTL → fall back to SuSiE-RSS on sumstats (record in manifest) |
| Reference | Denault et al., bioRxiv Aug 2025 – Nov 2025 |

### 2.2 L2 — AlphaGenome (Multimodal Substrate)

| Field | Specification |
|-------|---------------|
| Input | 1 Mb sequence window centered on $\mathrm{locus}(v)$, tissue label |
| Operator | AlphaGenome API call, modalities $\in \{\text{RNA, ATAC, H3K27ac, contact}\}$ |
| Outputs | $\sim$5000-dim multimodal embedding + per-modality log-fold-change vectors |
| Caching | Zarr key `(variant_id, tissue, model_version)` per `03 §11.3` |
| Standardization | Per-modality z-score on training fold only (P5) |

### 2.3 L3 — DFT (Fourier Lens)

| Field | Specification |
|-------|---------------|
| Input | Binned epigenomic signal $x \in \mathbb{R}^{N=1000}$ from the modality of interest |
| Pre-processing | Mean subtraction → Hann window → DFT (`02 §3.2`) |
| Outputs | 8 spectral summary statistics $F_1, \ldots, F_8$ (`02 §4`) |
| Per-tissue, per-modality | Computed independently; modality identifier preserved in the feature column name |
| Sanity check | Permutation test for $F_1$ (P3 in `04 §1`) |

### 2.4 L4 — Heat Kernel (Graph-Spectral Lens)

| Field | Specification |
|-------|---------------|
| Graph $G$ | E-P contact graph derived from tissue-matched Hi-C `.mcool` (5–10 kb resolution) |
| Nodes | Promoters + enhancers (from ENCODE cCRE, FANTOM5, Ensembl Regulatory) |
| Edges | KR-normalized Hi-C contact counts above a tissue-specific threshold |
| Operator | $K_t \cdot x \approx \sum_{m=0}^{3} c_m(t)\,T_m(\tilde{L})\,x$ (`02 §5.2`) |
| Input signal $x$ | AlphaGenome per-element score for nodes within 3 hops of $\mathrm{locus}(v)$ |
| Outputs | 2-hop and 3-hop smoothed scores + scalar Dirichlet energy $S$ (`02 §5.3`) |
| Library | PyTorch Geometric for sparse Laplacian and Chebyshev recursion |

### 2.5 L5 — Composed Classifier (FLAML → LightGBM)

| Field | Specification |
|-------|---------------|
| Feature vector | $\big[\,\text{AlphaGenome}_{\sim 5000} \;\big|\; \text{fSuSiE}_{5} \;\big|\; \text{DFT}_{8} \;\big|\; \text{heat}_{5}\,\big]$, $\sim 5018$ dim |
| HPO | `flaml.AutoML(estimator_list=["lgbm"], time_budget=120, metric="ap")` |
| Alternative drop-in | `flaml.default.LGBMClassifier` (zero-shot HPO) |
| Class imbalance handling | `is_unbalance=True` or `scale_pos_weight` tuned by FLAML |
| Interpretability | SHAP via `shap.TreeExplainer`; SHAP magnitudes are not p-values (P4 in `04 §1`) |
| Export artifact | ONNX (CPU-friendly) for downstream deployment |

### 2.6 L6 — MAPIE Mondrian Split Conformal Prediction

| Field | Specification |
|-------|---------------|
| Method | Split CP, Mondrian (per-tissue) grouping |
| Non-conformity score | $s_i = 1 - \hat{f}(X_i)[Y_i]$ |
| Quantile | $\hat{q}_g$ per tissue group; minimum group size 200 |
| Output | Prediction set $\mathcal{C}(X)$ with marginal coverage $\ge 1 - \alpha = 0.90$ |
| Library | `mapie` (version 1.x — note API change from 0.x; pin in `07`) |

---

## 3. Usability Shell — FastMCP, PydanticAI, Knowledge MCPs

The shell exists to make the scientific core usable by non-computational researchers. **It does not contribute to the novelty claim.** Replacing the entire shell with a CLI does not weaken the manuscript; this is by design.

### 3.1 FastMCP Server — Seven Typed Tools

```mermaid
flowchart LR
    AGENT[PydanticAI agent] --> S[FastMCP server]
    S --> T1[score_variant<br/>vcf_row, tissue, disease]
    S --> T2[find_credible_set<br/>locus, tissue]
    S --> T3[spectral_features<br/>variant_id, window_bp]
    S --> T4[smooth_contact_graph<br/>variant_id, t]
    S --> T5[calibrate_predictions<br/>alpha, calibration_set]
    S --> T6[explain_features<br/>variant_id, returns SHAP]
    S --> T7[cache_status]
```

Each tool returns a **strictly-typed Pydantic model**, so numerical hallucination by the calling LLM is structurally impossible — the LLM cannot fabricate fields that the schema does not declare.

### 3.2 PydanticAI Agent — Typed-Output Contract

| Property | Value |
|----------|-------|
| Model | model-agnostic (BYO-API-key: Claude, GPT, Gemini, or open-weight via vLLM) |
| Output type | Pydantic `BaseModel` subclass per tool |
| Hallucination guard | Schema validation on every tool call; LLM cannot insert free-text numbers |
| Role | Routes user intent to core tools + knowledge MCPs; composes structured biological narrative |
| Inference path | **The LLM is not in the scientific prediction loop.** It only orchestrates and explains. |

### 3.3 Knowledge MCPs (JSON-Registry-Configurable)

| MCP | Purpose | Source DB (per `03 §8`) |
|-----|---------|--------------------------|
| PubMed MCP | Literature grounding for variant / gene mentions | E-utilities (`pubmed_eutils`) |
| KEGG MCP | Pathway context for the affected gene | KEGG REST |
| STRING MCP | PPI neighborhood of the affected gene | STRING API |
| Lab-notes MCP (optional) | User-supplied private notes | Local filesystem MCP |

Registry config (example):

```json
{
  "mcp_servers": {
    "pubmed": {"command": "uvx", "args": ["pubmed-mcp"]},
    "kegg":   {"command": "uvx", "args": ["kegg-mcp"]},
    "string": {"command": "uvx", "args": ["string-mcp"]}
  }
}
```

### 3.4 Transport and Storage

| Concern | Choice | Rationale |
|---------|--------|-----------|
| HTTP transport | FastAPI | Mature; OpenAPI auto-docs |
| Container | Docker (multi-stage build) | Reproducible deployment |
| Tabular storage | Polars (in-memory) + DuckDB (persistent SQL) | Polars is fast and ergonomic; DuckDB is the Parquet-native query engine |
| Tensor cache | Zarr | Out-of-core array storage with chunked compression |
| Model artifact | LightGBM native `.txt` + ONNX | CPU inference; ONNX for cross-language deploy |

---

## 4. Request → Response Sequence (Illustrative)

```mermaid
sequenceDiagram
    participant U as User
    participant A as PydanticAI Agent
    participant M as FastMCP Server
    participant C as Scientific Core (L1–L6)
    participant K as Knowledge MCPs

    U->>A: "What does rs12345 do in cortex in AD context?"
    A->>M: score_variant(rs12345, cortex, AD)
    M->>C: run L1→L6 (cached after first call)
    C-->>M: PredictionSetSchema{labels, coverage, shap}
    M-->>A: typed Pydantic object
    A->>K: PubMed lookup(gene_X)
    K-->>A: ranked abstracts
    A->>M: explain_features(rs12345)
    M-->>A: SHAPSchema per feature group
    A-->>U: structured narrative grounded in typed outputs
```

---

## 5. Hard Separation Between Core and Shell (Reviewer-Facing Claim)

The manuscript states explicitly that:

1. **The scientific contribution is the spectral-trinity composition + conformal UQ** in $L_1$–$L_6$.
2. **PydanticAI / FastMCP / Knowledge MCPs are off-the-shelf plumbing**, used as a UX layer.
3. The system is fully usable without any LLM. A CLI wrapper around the FastMCP tools provides identical predictive output; the LLM-driven shell is an affordance, not a dependency.

This separation is the response to any "Why is the LLM in your scientific pipeline?" reviewer concern: **it isn't.**

---

## 6. Deployment Surface

```mermaid
flowchart LR
    DEV[Local dev: Python + Conda env] --> DOCKER[Docker image]
    DOCKER --> LAB[Lab server, 88 CPU]
    DOCKER --> COLAB[Colab Pro A100, GPU-accelerated AlphaGenome only]
    LAB --> MCP_RUNTIME[FastMCP server at port 8765]
    MCP_RUNTIME --> CLAUDE[Claude / GPT / Gemini desktop]
    MCP_RUNTIME --> CLI[CLI client, no LLM]
```

- All scientific-core inference except AlphaGenome (`L_2`) is CPU-only.
- AlphaGenome inference is pre-computed and cached; production inference is CPU-only via ONNX.
- The FastMCP server is the single integration point; an LLM client and a CLI client are interchangeable.

---

## 7. Cross-Reference Map

| If you need… | Go to |
|---------------|-------|
| Why the three lenses unify (theory) | `01_spectral_framework.md` |
| Authoritative DFT feature formulas | `02_mathematical_notation.md §4` |
| Required splits and Mondrian setup | `04_statistical_protocols.md` |
| Per-layer ablation outcomes | `06_validation_plan.md §Reduced Ablation Table` |
| Library versions and seeds | `07_reproducibility_and_execution.md` |

---

*Next: `06_validation_plan.md` for the ablation matrix, risk matrix, and decision criteria.*
