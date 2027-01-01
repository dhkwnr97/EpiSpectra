"""Pydantic schemas for the wavelet lens outputs (`docs/v3_05 §2`).

These schemas are *not* required for the in-pipeline feature flow (which uses
plain dicts of float keys for memory efficiency, mirroring the `assemble.py`
pattern), but they document the canonical shape of GPW + AGW outputs for the
PydanticAI shell and any downstream API caller.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from epispectra.research.wavelet.agw import (
    AGW_FEATURE_KEYS_PER_MODALITY,
    AGW_MODALITIES,
)
from epispectra.research.wavelet.gpw import GPW_FEATURE_KEYS


class GpwFeatures(BaseModel):
    """GPW features for one variant (v0.3.2; `docs/v3_02 §2.2`).

    Schema (28 feature cols):
      * 16 locus-broadcast (E_j×6, H, jstar per signal ρ ∈ {β, π})
      * 12 variant-anchored (l_j×6 per signal)

    Depth is clamped at ``pywt.dwt_max_level(512, 8) = 6`` (v0.3.2 deviation
    from the v3_02 §2.2 nominal j=1..9 — see `docs/known_caveats.md §depth_clamp`).
    """

    model_config = ConfigDict(strict=True, extra="forbid")

    locus_id: str = Field(..., description="Canonical locus identifier.")
    variant_id: str = Field(
        ...,
        description="Candidate variant (the variant-anchored coefficients reference it).",
    )
    features: dict[str, float] = Field(
        ...,
        description=f"Exactly {len(GPW_FEATURE_KEYS)} keys (16 locus + 12 variant). "
        "All-NaN when the below-gate (P < 30) path triggered.",
    )


class AgwFeatures(BaseModel):
    """AGW features for one (variant, tissue) pair (v0.3.2; `docs/v3_02 §2.3`).

    Schema: 17 cols per modality (E_j×7, H, jstar, l_j×7, L2). Total 68 cols
    across the 4-modality block. Depth clamped at ``pywt.dwt_max_level(1024, 8)
    = 7`` (v0.3.2 deviation; see `docs/known_caveats.md §depth_clamp`).
    """

    model_config = ConfigDict(strict=True, extra="forbid")

    variant_id: str = Field(..., description="Canonical chrN_pos_ref_alt ID.")
    tissue: str = Field(..., description="Tissue / biosample label.")
    available_modalities: tuple[str, ...] = Field(
        default=AGW_MODALITIES,
        description="M_t per v3_02 §2.3. Modalities absent from this set are NaN-filled.",
    )
    features: dict[str, float] = Field(
        ...,
        description="17 keys per modality across the 4-modality block "
        f"({sorted(AGW_FEATURE_KEYS_PER_MODALITY.keys())}).",
    )
