"""Per-modality standardizer (P5 prep).

AlphaGenome REF/ALT effects are passed to LightGBM as modality-qualified arrays;
we apply z-score standardization, **fit on the training fold only**, then save
the (mean, std) per modality and apply at test time without re-fitting.

M1 only declares the **spec** dataclass — fitting happens in M3 where the
training fold is constructed. M1's job is to ensure no other module
accidentally fits a standardizer before then. The `PerModalityStandardizer`
fit-fold guard lives in M2's `features/standardize.py`.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from epispectra.alphagenome.modalities import (
    CANONICAL_AG_MODALITIES,
    validate_modality,
)


@dataclass(frozen=True)
class PerModalityStandardizerSpec:
    """Declarative spec for the per-modality z-scorer fit in M3 (P5).

    Defined in M1 so that AlphaGenome batch outputs and downstream
    feature-assembly code can declare a TODO marker for "this standardizer
    must be fit on the training fold ONLY (P5)".

    Attributes
    ----------
    modality:
        One of `{"rna_seq", "atac", "chip_histone", "contact_maps"}`.
    mean, std:
        Per-modality scalars; populated only after `M3 fit()`. `None` in M1.
    fit_fold_id:
        Which CV fold the mean/std were fit on. Populated only after `fit()`.
        `None` in M1.
    """

    modality: str
    mean: float | None = None
    std: float | None = None
    fit_fold_id: int | None = None
    modalities_covered: tuple[str, ...] = field(default=CANONICAL_AG_MODALITIES)

    @property
    def is_fit(self) -> bool:
        """`True` once `mean` and `std` are populated (M3+ only)."""
        return self.mean is not None and self.std is not None

    def __post_init__(self) -> None:
        object.__setattr__(self, "modality", validate_modality(self.modality))
