"""Per-modality standardizer (P5 prep).

Per `docs/v2_04 §1 P5`: AlphaGenome logFC values are passed to LightGBM raw;
we apply z-score standardization, **fit on the training fold only**, then save
the (mean, std) per modality and apply at test time without re-fitting.

M1 only declares the **spec** dataclass — fitting happens in M3 where the
training fold is constructed. M1's job is to ensure no other module
accidentally fits a standardizer before then. The `PerModalityStandardizer`
fit-fold guard lives in M2's `features/standardize.py`.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class PerModalityStandardizerSpec:
    """Declarative spec for the per-modality z-scorer fit in M3 (P5).

    Defined in M1 so that AlphaGenome batch outputs and downstream
    feature-assembly code can declare a TODO marker for "this standardizer
    must be fit on the training fold ONLY (P5)".

    Attributes
    ----------
    modality:
        One of `{"rna", "atac", "h3k27ac", "contact"}`.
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
    modalities_covered: tuple[str, ...] = field(
        default=("rna", "atac", "h3k27ac", "contact")
    )

    @property
    def is_fit(self) -> bool:
        """`True` once `mean` and `std` are populated (M3+ only)."""
        return self.mean is not None and self.std is not None
