"""Ablation configuration dataclass + lens-prefix policy.

Per `docs/v3_06 §2` (v0.3.1 reduced ablation matrix):

    A0  Full v3.1: AlphaGenome + SuSiE-RSS + GPW + AGW + DFT + heat + LightGBM + Mondrian CP
    A1  A0 − Conformal (point predictions only)
    A2a A0 − GPW (statistical-signal wavelet half)
    A2b A0 − AGW (chromatin-perturbation wavelet half)
    A2c A0 − L1a SuSiE-RSS (drops finemap__* covariates; GPW falls back to NaN since
        its β̂/π input is gone)
    A3  A0 − DFT (Fourier lens)
    A4  A0 − heat kernel (graph lens)
    A5  A0 with TabPFN-Wide replacing LightGBM
    A6  A0 with FLAML+CatBoost replacing FLAML+LightGBM
    A7  A0 with AutoGluon replacing FLAML+LightGBM

Lens disabling is implemented as column-prefix masks (matching the prefixes
established in `features/assemble.py`): drop columns matching the disabled
lens prefix BEFORE handing the matrix to the classifier. AlphaGenome columns
(`ag_*`) are never ablated — AG is the substrate, not a lens.

The wavelet lens is now logically dual (`docs/v3_01 §2`): A2a / A2b /
A2c independently estimate the contribution of GPW, AGW, and L1a SuSiE-RSS.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# Column-prefix → lens mapping. Must match features/assemble.py exactly.
LENS_PREFIXES: dict[str, str] = {
    "finemap": "finemap__",
    "gpw": "gpw__",
    "agw": "agw__",
    "dft": "dft_",
    "heat": "graph__",
}


@dataclass(frozen=True)
class AblationConfig:
    """One row of the M4 ablation matrix.

    Attributes
    ----------
    id:
        Short identifier, e.g. `"A0"`, `"A2a"`.
    name:
        Human-readable name printed in the report.
    use_finemap:
        If `False`, drop columns with prefix `finemap__` (L1a SuSiE-RSS outputs).
    use_gpw:
        If `False`, drop columns with prefix `gpw__` (L1b GPW wavelet features).
    use_agw:
        If `False`, drop columns with prefix `agw__` (L2b AGW wavelet features).
    use_dft:
        If `False`, drop columns with prefix `dft_`.
    use_heat:
        If `False`, drop columns with prefix `graph__`.
    use_alphagenome:
        Always `True` per blueprint (AG is the substrate, not a lens).
    classifier:
        `"lightgbm"` (default) or `"tabpfn_wide"` (A5 only).
    apply_conformal:
        If `False`, emit point predictions only (A1).
    notes:
        Free-text annotation written to the report.
    """

    id: str
    name: str
    use_finemap: bool = True
    use_gpw: bool = True
    use_agw: bool = True
    use_dft: bool = True
    use_heat: bool = True
    use_alphagenome: bool = True
    classifier: str = "lightgbm"
    apply_conformal: bool = True
    notes: str = ""

    # Tuple of column-prefix strings to MASK (drop) under this config.
    # Computed in __post_init__ to keep the dataclass frozen-safe.
    disabled_prefixes: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        prefixes: list[str] = []
        if not self.use_finemap:
            prefixes.append(LENS_PREFIXES["finemap"])
        if not self.use_gpw:
            prefixes.append(LENS_PREFIXES["gpw"])
        if not self.use_agw:
            prefixes.append(LENS_PREFIXES["agw"])
        if not self.use_dft:
            prefixes.append(LENS_PREFIXES["dft"])
        if not self.use_heat:
            prefixes.append(LENS_PREFIXES["heat"])
        object.__setattr__(self, "disabled_prefixes", tuple(prefixes))

    def lens_summary(self) -> str:
        """One-line lens enablement string for the report.

        Format: '+ag +finemap +gpw +agw +dft +heat clf=lightgbm +cp'.
        """
        items = ["+ag"]
        items.append("+finemap" if self.use_finemap else "-finemap")
        items.append("+gpw" if self.use_gpw else "-gpw")
        items.append("+agw" if self.use_agw else "-agw")
        items.append("+dft" if self.use_dft else "-dft")
        items.append("+heat" if self.use_heat else "-heat")
        items.append(f"clf={self.classifier}")
        items.append("+cp" if self.apply_conformal else "-cp")
        return " ".join(items)
