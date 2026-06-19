"""Canonical A0..A7 ablation matrix per `docs/v3_06 §2` (v0.3.1).

The wavelet lens is now dual-source (GPW + AGW) per docs/v3_01 §2, so the
former single A2 = "−fSuSiE" ablation is split into three sub-ablations
that independently estimate the contribution of each information source:

* A2a — drops GPW (statistical-signal wavelet, L1b)
* A2b — drops AGW (chromatin-perturbation wavelet, L2b)
* A2c — drops L1a SuSiE-RSS-derived finemap__* covariates (PIP, CS-id, etc.)
"""

from __future__ import annotations

from epispectra.ablation.configs import AblationConfig

ABLATIONS: dict[str, AblationConfig] = {
    "A0": AblationConfig(
        id="A0",
        name="Full v3.1",
        use_finemap=True,
        use_gpw=True,
        use_agw=True,
        use_dft=True,
        use_heat=True,
        classifier="lightgbm",
        apply_conformal=True,
        notes="Reference configuration; all lenses + Mondrian CP.",
    ),
    "A1": AblationConfig(
        id="A1",
        name="−Conformal",
        use_finemap=True,
        use_gpw=True,
        use_agw=True,
        use_dft=True,
        use_heat=True,
        classifier="lightgbm",
        apply_conformal=False,
        notes="Point predictions only; tests the UQ contribution.",
    ),
    "A2a": AblationConfig(
        id="A2a",
        name="−GPW",
        use_gpw=False,
        notes=(
            "Drops the GWAS-Posterior Wavelet (L1b). Tests the statistical-"
            "signal arm of the wavelet lens in isolation."
        ),
    ),
    "A2b": AblationConfig(
        id="A2b",
        name="−AGW",
        use_agw=False,
        notes=(
            "Drops the AlphaGenome Variant-Effect Wavelet (L2b). Tests the "
            "chromatin-perturbation arm of the wavelet lens in isolation."
        ),
    ),
    "A2c": AblationConfig(
        id="A2c",
        name="−L1a (SuSiE-RSS)",
        use_finemap=False,
        notes=(
            "Drops L1a SuSiE-RSS-derived finemap__* covariates (PIP, CS-id, "
            "CS-size, posterior β̂). GPW columns are kept (they would in "
            "practice be NaN since their β̂/π inputs are gone — a real run "
            "with this ablation should also disable use_gpw)."
        ),
    ),
    "A3": AblationConfig(
        id="A3",
        name="−DFT",
        use_dft=False,
        notes="Drops the Fourier lens (F_1..F_8).",
    ),
    "A4": AblationConfig(
        id="A4",
        name="−heat",
        use_heat=False,
        notes="Drops the graph-Laplacian lens (heat-kernel + Dirichlet).",
    ),
    "A5": AblationConfig(
        id="A5",
        name="+TabPFN-Wide",
        classifier="tabpfn_wide",
        notes=(
            "Substitutes TabPFN-Wide for LightGBM; documents LightGBM as a "
            "fair representative."
        ),
    ),
    "A6": AblationConfig(
        id="A6",
        name="+FLAML-CatBoost",
        classifier="flaml_catboost",
        notes=(
            "Replaces FLAML+LightGBM with FLAML+CatBoost; tests boosting-"
            "library choice. Becomes preferred when categorical features "
            "(vep_consequence, chromHMM_state) are added."
        ),
    ),
    "A7": AblationConfig(
        id="A7",
        name="+AutoGluon",
        classifier="autogluon",
        notes=(
            "Replaces FLAML+LightGBM with AutoGluon best_v150 ensembling. "
            "Default shift criterion: >= 2% AUPRC AND per-tissue Mondrian "
            "coverage holds."
        ),
    ),
}


# The 9 contrasts the v3.1 blueprint reports for §2.2 multiple-testing
# correction. A0 is the reference; each contrast is "A0 minus A_k" for
# k in the tuple below.
CONTRAST_IDS: tuple[str, ...] = (
    "A1",
    "A2a",
    "A2b",
    "A2c",
    "A3",
    "A4",
    "A5",
    "A6",
    "A7",
)
N_CONTRASTS: int = len(CONTRAST_IDS)
