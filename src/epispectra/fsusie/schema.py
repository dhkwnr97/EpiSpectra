"""Pydantic schemas for fSuSiE outputs (`docs/v2_05 §2.1`).

`L_SuSiE` (default 10) is the number of single-effect components, distinct
from the graph Laplacian `L`. Per `docs/v2_02 §2`, always write the
subscript — never abbreviate to `L`.

`α_fSuSiE` (default 0.95) is the credible-set coverage, distinct from
`α_MAPIE` (default 0.10) — always qualify when ambiguous.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class FSusieResult(BaseModel):
    """Output of a single fSuSiE fit on one locus.

    Attributes follow `docs/v2_05 §2.1 L1 outputs` and the SuSiE conventions
    documented in Context7 (`/stephenslab/susier`).
    """

    model_config = ConfigDict(strict=True, extra="forbid")

    variant_ids: list[str] = Field(
        ...,
        description="Canonical chrN_pos_ref_alt IDs in the order SuSiE processed.",
    )
    pip: list[float] = Field(
        ...,
        description="Posterior inclusion probability per variant (∈ [0, 1]).",
    )
    cs_id: list[int] = Field(
        ...,
        description="Credible-set membership per variant; −1 = not in any CS.",
    )
    cs_size: int = Field(
        ...,
        ge=0,
        description="Number of distinct credible sets reported (counts unique CS labels).",
    )
    theta_hat: list[float] = Field(
        ...,
        description="Per-scale scalar wavelet-domain effect sizes "
                    "(blueprint emits 5 scales).",
    )
    alpha_fsusie: float = Field(
        default=0.95, gt=0.0, lt=1.0,
        description="Credible-set coverage threshold used.",
    )
    L_SuSiE: int = Field(
        default=10, ge=1,
        description="Number of single-effect components requested.",
    )
    ld_panel: str = Field(
        default="unknown",
        description="Identifier of the LD reference panel used (P2 audit trail).",
    )
    n_ref: int = Field(
        default=0, ge=0,
        description="Sample size of the LD reference panel (P2 audit trail).",
    )
    kappa: float = Field(
        default=0.0, ge=0.0,
        description="Regularization R ← R + κI applied if cond(R) > 1e6 (P2).",
    )
    fallback_used: str | None = Field(
        default=None,
        description="If non-null: name of fallback path used "
                    "(e.g. 'SuSiE-RSS' when fSuSiE didn't converge).",
    )
