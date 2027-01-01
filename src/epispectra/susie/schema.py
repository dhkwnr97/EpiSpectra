"""Pydantic schema for SuSiE-RSS fine-mapping outputs (`docs/v3_05 §2.1`).

`L_SuSiE` (default 10) is the number of single-effect components, distinct
from the graph Laplacian `L`. Per `docs/v3_02 §2`, always write the
subscript — never abbreviate to `L`.

`coverage` / `alpha` (default 0.95) is the credible-set coverage, distinct
from `α_MAPIE` (default 0.10) — always qualify when ambiguous.

The `theta_hat` field that previously existed on `FSusieResult` has been
**removed** in v0.3.1. fSuSiE's wavelet-domain scale effects are replaced by
GPW per-scale energies computed pure-Python in `epispectra.research.wavelet.gpw`
from the `posterior_beta` and `pip` vectors stored here.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class FineMapResult(BaseModel):
    """Output of a single SuSiE-RSS fit on one locus (was `FSusieResult`).

    Attributes follow `docs/v3_05 §2.1 L1a outputs` and the SuSiE conventions
    documented in Context7 (`/stephenslab/susier`).
    """

    model_config = ConfigDict(strict=True, extra="forbid")

    variant_ids: list[str] = Field(
        ...,
        description="Canonical chrN_pos_ref_alt IDs in the order SuSiE-RSS processed.",
    )
    pip: list[float] = Field(
        ...,
        description="Posterior inclusion probability per variant (∈ [0, 1]).",
    )
    posterior_beta: list[float] = Field(
        ...,
        description="Posterior mean effect β̂ per variant. Aggregated over the "
        "L_SuSiE single effects via colSums(α * μ). Consumed by GPW (L1b).",
    )
    cs_id: list[int] = Field(
        ...,
        description="Credible-set membership per variant; −1 = not in any CS.",
    )
    cs_size: list[int] = Field(
        ...,
        description="Size of the credible set each variant belongs to; 0 if not in any CS.",
    )
    n_credible_sets: int = Field(
        default=0,
        ge=0,
        description="Total number of credible sets reported in this locus.",
    )
    coverage: float = Field(
        default=0.95,
        gt=0.0,
        lt=1.0,
        description="Credible-set coverage α used (susie_rss `coverage` argument).",
    )
    L_SuSiE: int = Field(
        default=10,
        ge=1,
        description="Number of single-effect components requested.",
    )
    ld_panel: str = Field(
        default="unknown",
        description="Identifier of the LD reference panel used (P2 audit trail).",
    )
    n_ref: int = Field(
        default=0,
        ge=0,
        description="Sample size of the LD reference panel (P2 audit trail).",
    )
    kappa: float = Field(
        default=0.0,
        ge=0.0,
        description="Regularization R ← R + κI applied if cond(R) > 1e6 (P2).",
    )
    fallback_used: str | None = Field(
        default=None,
        description="If non-null: name of fallback path used "
        "(e.g. 'susie_rss_failed' when SuSiE-RSS did not converge).",
    )
