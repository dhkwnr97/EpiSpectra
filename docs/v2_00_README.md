# EpiSpectra (formerly ChromEpiAgent v3) — Master Blueprint

**A Wavelet–Fourier–Graph-Spectral Mathematical Framework for Non-coding Variant Interpretation, with a Typed LLM Orchestration Shell**

> **Project codename:** EpiSpectra
> **Version:** v3 (frozen working blueprint)
> **Scope:** CPU-deployable bioinformatics tool for variant effect prediction (VEP) on non-coding regions, validated on senescence and Alzheimer's disease (AD) loci.

---

## 1. One-Sentence Pitch

EpiSpectra decodes the epigenome through **three complementary spectral lenses** — wavelet (fSuSiE for fine-mapping), Fourier (DFT for chromatin instability rhythm), and graph-Laplacian (heat kernel for distal regulatory propagation) — wraps AlphaGenome predictions with conformal uncertainty, and exposes the whole stack as a CPU-deployable MCP (Model Context Protocol) server with a PydanticAI typed-output shell for non-computational researchers.

**Single line that captures v3's contribution:**

> *"Three spectral lenses (wavelet · Fourier · graph-Laplacian) decode the epigenome around any non-coding variant; conformal prediction certifies the uncertainty; FastMCP and PydanticAI deliver it to the user — all on CPU."*

---

## 2. Document Map (read in this order)

| # | File | Purpose | Audience |
|---|------|---------|----------|
| **00** | `00_README.md` (this file) | Pitch, navigation, claims, what's in/out | All readers |
| **01** | `01_spectral_framework.md` | Theoretical core: the three spectral lenses and why they unify | Reviewer (theory) |
| **02** | `02_mathematical_notation.md` | Authoritative symbols, formulas, DFT feature table | Implementer, reviewer (rigor check) |
| **03** | `03_data_sources.md` | Open-source database catalog (T1/T2/T3 access tiers) + raw-data directory schema for manual collection | Researcher collecting data |
| **04** | `04_statistical_protocols.md` | Pitfalls (P1–P5), hyperparameter defaults, data splitting protocol | Implementer, reviewer (statistics) |
| **05** | `05_system_architecture.md` | Scientific core (L1–L6) + Usability shell (MCP, PydanticAI) with Mermaid diagrams | Engineer, reviewer (system claims) |
| **06** | `06_validation_plan.md` | Ablation matrix, risk matrix, decision criteria | Reviewer (empirical strength) |
| **07** | `07_reproducibility_and_execution.md` | Software pins, seeds, hardware, 6-month timeline, Week-1 quickstart | Implementer |

**Cross-references** use the form `[02 §DFT features]` meaning "file 02, section DFT features".

---

## 3. What Changed in v3 (relative to v2_critic1)

| Change | Direction | Justification |
|--------|-----------|---------------|
| ❌ Mendelian Randomization (MR) removed | strict parsimony | Redundant with fSuSiE + colocalization; pleiotropy assumptions weaken the causal claim |
| ❌ Methylation Haplotype Block (MHB) removed | strict parsimony | Subsumed mathematically by fSuSiE wavelet decomposition |
| ❌ Caduceus-Phylo removed | strict parsimony | Doubles cache size with no benchmark-validated complementarity to AlphaGenome |
| ✅ **DFT spectral features ADDED** | mathematical insight | Completes the spectral trinity (see `01_spectral_framework.md`) |
| ✅ **PydanticAI shell EXPLICITLY ADDED** | UX layer | Typed outputs prevent LLM hallucination; hard-separated from the novelty claim |
| ✅ **Knowledge MCPs ADDED** | pragmatic value | PubMed / KEGG / STRING MCPs via JSON registry |
| ❌ LangGraph stays REMOVED | architectural fit | FastMCP tools are stateless; LangGraph adds a verbose state machine for no gain |
| ❌ HuggingFace Spaces REJECTED | strict parsimony | 핵심 deliverable 아님 (not a core deliverable); MCP server is sufficient |
| ✅ **FLAML added as HPO (Hyperparameter Optimization) automation** | usability | `flaml.default.LGBMClassifier` is drop-in; faster than Optuna in the FLAML 2021 benchmark |
| ✅ **Unified "Spectral Epigenomics" framing** | conceptual unity | A single coherent mathematical paradigm replaces grab-bag justification |

---

## 4. What v3 Explicitly Claims vs Does Not Claim

### ✅ DOES claim

1. **A unified spectral framework** for non-coding variant interpretation: three classical L²-self-adjoint decompositions (wavelet, Fourier, graph-Laplacian) composed under one paradigm.
2. **Empirical contribution of each spectral lens** via principled ablation (see `05_validation_plan.md`).
3. **Distribution-free conformal uncertainty** over the composed pipeline with documented exchangeability handling (Mondrian CP per tissue).
4. **CPU-deployable MCP-native delivery** to non-computational researchers via a strictly-typed PydanticAI shell.

### ❌ DOES NOT claim

- Novelty in PydanticAI / MCP architecture — these are mature tools used as plumbing only.
- Causal inference about epigenomics — that is a separate research program (MR was deliberately removed).
- A new foundation model — AlphaGenome is the substrate, not the contribution.
- Novelty in senescence biology itself — senescence is used as a validation case study, not the central finding.

---

## 5. High-Level Architecture (preview)

```mermaid
flowchart TB
    subgraph CORE["SCIENTIFIC CORE — novelty-bearing"]
        L1[L1 fSuSiE → WAVELET lens]
        L2[L2 AlphaGenome → multimodal substrate]
        L3[L3 DFT → FOURIER lens, 8 features]
        L4[L4 Heat kernel → GRAPH-SPECTRAL lens]
        L5[L5 LightGBM via FLAML, with SHAP]
        L6[L6 MAPIE Mondrian conformal UQ]
        L1 --> L5
        L2 --> L3 --> L5
        L2 --> L4 --> L5
        L2 --> L5
        L5 --> L6
    end
    subgraph SHELL["USABILITY SHELL — NOT a novelty claim"]
        MCP[FastMCP, 7 typed tools]
        AGENT[PydanticAI agent]
        KB[Knowledge MCPs: PubMed / KEGG / STRING]
        MCP --> AGENT
        KB --> AGENT
    end
    L6 --> MCP
```

Full diagram and per-layer detail: `05_system_architecture.md`.

---

## 6. Publishability Argument (Brief)

| Dimension | v2_critic1 | v3 | Note |
|-----------|------------|----|------|
| Scientific layers | 5 | 6 | +1 DFT (8 cheap features, CPU-only) |
| Usability shell components | 3 | 5 | +2 (PydanticAI + Knowledge MCPs, hard-separated) |
| Foundation models | 1 | 1 | Unchanged (AlphaGenome) |
| Ablation configurations | 6 | 6 | Unchanged (see `06_validation_plan.md`) |
| Estimated build time | 5–5.5 months | 6 months | +0.5 month for DFT + shell |
| LLM in inference loop? | no | **no** | Shell is strictly UX; not in the scientific claim |

The 4-way intersection — **AlphaGenome + fSuSiE wavelet priors + DFT spectral features + graph-Laplacian heat kernel + conformal UQ (Uncertainty Quantification) + MCP-typed deployment** — is genuinely open after a 145+ reference review. Individual spectral methods exist on Hi-C (essHi-C, Bioinformatics 2021), ATAC-seq (bioRxiv 2019), and methylation (fSuSiE, Denault 2025), but their composition under one mathematical paradigm for non-coding variant interpretation is, to the authors' knowledge, unpublished.

---

## 7. Final Recommendation

Proceed with v3 as the working blueprint. The decisive moves are:

1. The **Fourier/DFT contribution** is genuinely valuable when reframed as part of a unified spectral framework rather than a senescence-specific gimmick.
2. **PydanticAI shell is correctly placed** as a usability layer, NOT a novelty claim, with typed-output guarantees that make the LLM useful but not load-bearing.
3. **MR / MHB / Caduceus-Ph stay removed** for the strict-parsimony reasons recorded above.
4. **Senescence is the validation case, not the framing.** The method is disease-general; senescence is biologically tractable and well-documented enough to serve as the demonstration of method utility.

---

*Next: read `01_spectral_framework.md` for the mathematical core, or jump to `07_reproducibility_and_execution.md` §Week 1 if you are starting implementation.*
