"""Canonical A0..A5 ablation matrix (`docs/v2_06 §2`)."""

from __future__ import annotations

from epispectra.ablation.configs import AblationConfig

ABLATIONS: dict[str, AblationConfig] = {
    "A0": AblationConfig(
        id="A0", name="Full v3",
        use_fsusie=True, use_dft=True, use_heat=True,
        classifier="lightgbm", apply_conformal=True,
        notes="Reference configuration; all lenses + Mondrian CP.",
    ),
    "A1": AblationConfig(
        id="A1", name="−Conformal",
        use_fsusie=True, use_dft=True, use_heat=True,
        classifier="lightgbm", apply_conformal=False,
        notes="Point predictions only; tests the UQ contribution.",
    ),
    "A2": AblationConfig(
        id="A2", name="−fSuSiE",
        use_fsusie=False, use_dft=True, use_heat=True,
        classifier="lightgbm", apply_conformal=True,
        notes="Drops the wavelet lens; tests its incremental contribution.",
    ),
    "A3": AblationConfig(
        id="A3", name="−DFT",
        use_fsusie=True, use_dft=False, use_heat=True,
        classifier="lightgbm", apply_conformal=True,
        notes="Drops the Fourier lens (F_1..F_8).",
    ),
    "A4": AblationConfig(
        id="A4", name="−heat",
        use_fsusie=True, use_dft=True, use_heat=False,
        classifier="lightgbm", apply_conformal=True,
        notes="Drops the graph-Laplacian lens (heat-kernel + Dirichlet).",
    ),
    "A5": AblationConfig(
        id="A5", name="+TabPFN-Wide",
        use_fsusie=True, use_dft=True, use_heat=True,
        classifier="tabpfn_wide", apply_conformal=True,
        notes="Substitutes TabPFN-Wide for LightGBM; documents LightGBM as a fair representative.",
    ),
}


# The 5 contrasts the blueprint reports for §2.2 multiple-testing correction.
# A0 is the reference; each contrast is "A0 minus A_k" for k in {1..5}.
CONTRAST_IDS: tuple[str, ...] = ("A1", "A2", "A3", "A4", "A5")
N_CONTRASTS: int = len(CONTRAST_IDS)
