r"""Pydantic schemas for the typed shell.

M0 ships minimal stubs sufficient for `pyright --strict` to resolve the
`TYPE_CHECKING` imports in `epispectra.facade`. M5 will expand these with the
full field set documented in `docs/implementation_roadmap.md §6.3` and freeze
them before the case-study scripts in M6 depend on them.

Stubs use `extra="forbid"` (per Context7 pydantic 2 strict-mode docs) so that
M5's expansion never silently accepts a stale field name from a downstream
caller.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class _StrictBase(BaseModel):
    r"""Common base for all EpiSpectra shell schemas.

    `strict=True` rejects implicit type coercion (e.g. `"1"` → `1`).
    `extra="forbid"` rejects unknown fields.
    """

    model_config = ConfigDict(strict=True, extra="forbid")


class PredictionSet(_StrictBase):
    r"""Output of `EpiSpectra.score()` and `score_batch()` (full schema in M5)."""

    variant_id: str
    tissue: str
    disease: str | None = None
    labels_in_set: list[str] = Field(default_factory=list)
    prediction_probability_pathogenic: float = Field(default=0.0, ge=0.0, le=1.0)
    per_group_coverage: dict[str, float] = Field(default_factory=dict)
    alpha_mapie: float = Field(default=0.10, gt=0.0, lt=1.0)


class CredibleSetResult(_StrictBase):
    r"""Output of `EpiSpectra.find_credible_set()` (full schema in M5)."""

    locus: str
    tissue: str
    cs_id: int = -1
    cs_size: int = 0
    pip_vector: dict[str, float] = Field(default_factory=dict)
    alpha_fsusie: float = Field(default=0.95, gt=0.0, lt=1.0)
    fallback_used: str | None = None


class CacheStatus(_StrictBase):
    r"""Output of `EpiSpectra.cache_status()` (full schema in M5)."""

    n_variants_cached: int = Field(default=0, ge=0)
    n_tissues_cached: int = Field(default=0, ge=0)
    zarr_root: str = ""
    checksums_path: str = ""
