"""Ablation configuration dataclass + lens-prefix policy.

Per `docs/v2_06 §2`:

    A0  Full v3: AlphaGenome + fSuSiE + DFT + heat + LightGBM + Mondrian CP
    A1  A0 − Conformal (point predictions only)
    A2  A0 − fSuSiE (wavelet lens)
    A3  A0 − DFT (Fourier lens)
    A4  A0 − heat kernel (graph lens)
    A5  A0 with TabPFN-Wide replacing LightGBM

Lens disabling is implemented as column-prefix masks (matching the prefixes
established in `features/assemble.py`): drop columns matching the disabled
lens prefix BEFORE handing the matrix to the classifier. AlphaGenome columns
(`ag_*`) are never ablated — AG is the substrate, not a lens.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# Column-prefix → lens mapping. Must match features/assemble.py exactly.
LENS_PREFIXES: dict[str, str] = {
    "fsusie": "fsusie__",
    "dft": "dft_",
    "heat": "graph__",
}


@dataclass(frozen=True)
class AblationConfig:
    """One row of the M4 ablation matrix.

    Attributes
    ----------
    id:
        Short identifier, e.g. `"A0"`, `"A2"`.
    name:
        Human-readable name printed in the report.
    use_fsusie:
        If `False`, drop columns with prefix `fsusie__`.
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
    use_fsusie: bool = True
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
        if not self.use_fsusie:
            prefixes.append(LENS_PREFIXES["fsusie"])
        if not self.use_dft:
            prefixes.append(LENS_PREFIXES["dft"])
        if not self.use_heat:
            prefixes.append(LENS_PREFIXES["heat"])
        # Frozen dataclass: bypass __setattr__
        object.__setattr__(self, "disabled_prefixes", tuple(prefixes))

    def lens_summary(self) -> str:
        """One-line lens enablement string for the report ('+ag +fsusie +dft +heat')."""
        items = ["+ag"]
        items.append("+fsusie" if self.use_fsusie else "-fsusie")
        items.append("+dft" if self.use_dft else "-dft")
        items.append("+heat" if self.use_heat else "-heat")
        items.append(f"clf={self.classifier}")
        items.append("+cp" if self.apply_conformal else "-cp")
        return " ".join(items)
