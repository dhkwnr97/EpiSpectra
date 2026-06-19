"""Pydantic schemas for the EpiSpectra shell (M5).

Every MCP tool exposes a strict pydantic `BaseModel` for both input (where
applicable) and output. `ConfigDict(strict=True, extra="forbid")` means:

- No type coercion: an int passed where a float is expected raises.
- No unknown fields: an LLM that fabricates a field name gets a ValidationError.

This is the P4 + LLM-hallucination guard: the LLM CANNOT invent fields that
the schema doesn't declare. The schema is the contract.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class _StrictBase(BaseModel):
    """Common parent for every shell schema."""

    model_config = ConfigDict(strict=True, extra="forbid")


# ----- Input schemas -----


class VCFRowInput(_StrictBase):
    """One-variant input. Matches the canonical VCF column set we care about."""

    chromosome: str = Field(..., description="GRCh38 chromosome, e.g. 'chr1'.")
    position: int = Field(..., ge=1, description="1-based GRCh38 position.")
    ref: str = Field(..., min_length=1, max_length=1, description="Single-base reference allele.")
    alt: str = Field(..., min_length=1, max_length=1, description="Single-base alternate allele.")

    def to_variant_id(self) -> str:
        """Canonical EpiSpectra variant identifier."""
        return f"{self.chromosome}_{self.position}_{self.ref.upper()}_{self.alt.upper()}"


# ----- Core output schemas -----


class PredictionSet(_StrictBase):
    """Output of `EpiSpectra.score()` and `score_batch()`.

    Captures (a) the point prediction, (b) the Mondrian conformal prediction
    set, (c) per-tissue empirical coverage, (d) the audit fields needed to
    re-trace the inference to a run-log entry.
    """

    variant_id: str = Field(..., description="Canonical chr{N}_{pos}_{ref}_{alt} ID.")
    tissue: str
    disease: str | None = None

    prediction_probability_pathogenic: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="P(label=1 | features) from the trained LightGBM ensemble.",
    )
    labels_in_set: list[int] = Field(
        ...,
        description="Class indices present in the Mondrian prediction set. "
        "For binary classification: subset of {0, 1}.",
    )
    set_contains_pathogenic: bool = Field(
        ...,
        description="Convenience: 1 in labels_in_set. True if the set covers the pathogenic class.",
    )

    alpha_mapie: float = Field(
        default=0.10,
        gt=0.0,
        lt=1.0,
        description="Target miscoverage rate of the conformal prediction.",
    )
    per_group_quantile: float | None = Field(
        default=None,
        description="The Mondrian q̂_g used for this variant's tissue. "
        "None if the conformal calibrator was not in scope.",
    )

    model_version: str = Field(
        default="alphagenome-1.0.2",
        description="AlphaGenome model version used in this inference (audit trail).",
    )
    run_log_timestamp: str | None = Field(
        default=None,
        description="ISO 8601 timestamp of the M3 training run that produced "
        "the artifacts; lets the user pull the full audit record.",
    )


class CredibleSetResult(_StrictBase):
    """Output of `find_credible_set()` (M2 L1a SuSiE-RSS, v0.3.1)."""

    locus: str
    tissue: str
    cs_id: int = Field(default=-1, description="−1 if variant is not in any CS.")
    cs_size: int = Field(default=0, ge=0)
    pip_vector: dict[str, float] = Field(
        default_factory=dict,
        description="variant_id → posterior inclusion probability (∈ [0, 1]).",
    )
    coverage: float = Field(
        default=0.95,
        gt=0.0,
        lt=1.0,
        description="SuSiE-RSS credible-set coverage α (was 'alpha_fsusie' in v0.2).",
    )
    L_SuSiE: int = Field(default=10, ge=1)
    ld_panel: str = Field(default="unknown")
    n_ref: int = Field(default=0, ge=0)
    kappa: float = Field(default=0.0, ge=0.0)
    fallback_used: str | None = None


class SpectralFeatures(_StrictBase):
    """Output of `spectral_features()` (M2 DFT lens, one modality)."""

    variant_id: str
    tissue: str
    modality: str = Field(..., description="One of {atac, h3k27ac, h3k9ac, rna}.")
    window_bp: int = Field(default=1_000_000, ge=1)
    bin_size_bp: int = Field(default=1000, ge=1)
    k_star: int = Field(..., ge=0, description="High/low cutoff index (default ⌊N/4⌋).")
    f_bar: float | None = Field(default=None, description="Mean frequency index Σ k·p_k.")

    F_1: float | None = Field(default=None, description="High-frequency power.")
    F_2: float | None = Field(default=None, description="Low-frequency power.")
    F_3: float | None = Field(
        default=None, description="Spectral entropy (bits). NaN on constant signal."
    )
    F_4: int | None = Field(default=None, description="Peak frequency index (1-based).")
    F_5: float | None = Field(default=None, description="Bandwidth.")
    F_6: float | None = Field(default=None, description="Spectral slope (OLS log P_k vs log k).")
    F_7: float | None = Field(default=None, description="High/low ratio F_1 / (F_2 + 1e-9).")
    F_8: float | None = Field(default=None, description="Excess kurtosis.")


class GraphFeatures(_StrictBase):
    """Output of `smooth_contact_graph()` (M2 heat-kernel lens)."""

    variant_id: str
    tissue: str

    dirichlet_energy: float = Field(..., description="S(x) = xᵀLx ≥ 0.")
    smoothed_2hop: float = Field(..., description="Mean of K_t·x over 2-hop neighborhood.")
    smoothed_3hop: float = Field(..., description="Mean of K_t·x over 3-hop neighborhood.")
    local_clustering_coef: float = Field(..., ge=0.0, le=1.0)

    chebyshev_order_M: int = Field(default=3, ge=0, description="Polynomial order.")
    diffusion_time_t: float = Field(default=1.0, ge=0.0)
    hic_resolution_bp: int = Field(default=10_000, ge=1)
    n_nodes_in_graph: int = Field(default=0, ge=0)


class ShapExplanation(_StrictBase):
    """Output of `explain_features()` (M3 SHAP attribution).

    Per P4: SHAP magnitudes are NOT p-values. The `note` field is always
    surfaced in the LLM agent's narrative so end-users do not misinterpret.
    """

    variant_id: str
    tissue: str
    per_group_abs_shap: dict[str, float] = Field(
        ...,
        description="{alphagenome, fourier, graph, wavelet} → sum of mean(|SHAP|) "
        "across columns in that group.",
    )
    top_k_features: list[tuple[str, float]] = Field(
        default_factory=list,
        description="Top-k features by |SHAP|. Names use the canonical "
        "prefix convention (ag_*, dft_*, graph__*, finemap__*, gpw__*, agw__*).",
    )
    note: str = Field(
        default="SHAP magnitudes are NOT p-values (P4). "
        "Treat as feature-contribution diagnostics, not significance tests.",
    )


class CalibrationReport(_StrictBase):
    """Output of `calibrate_predictions()` (M3 Mondrian audit)."""

    alpha_mapie: float = Field(..., gt=0.0, lt=1.0)
    per_group_quantile: dict[str, float] = Field(
        ...,
        description="Tissue → q̂_g from the M3 calibrator.",
    )
    per_group_coverage: dict[str, float] = Field(
        default_factory=dict,
        description="Tissue → empirical coverage on the test half (if available).",
    )
    failing_groups: list[str] = Field(
        default_factory=list,
        description="Tissues whose coverage fell below 0.85·(1−α) per P1.",
    )
    floor_factor: float = Field(default=0.85, ge=0.0, le=1.0)
    coverage_floor: float = Field(
        ...,
        description="floor_factor · (1 − alpha_mapie). PASS bar.",
    )


class CacheStatus(_StrictBase):
    """Output of `cache_status()` (M1 Zarr cache + DuckDB inventory)."""

    n_variants_cached: int = Field(default=0, ge=0)
    n_tissues_cached: int = Field(default=0, ge=0)
    n_modalities_per_tissue: dict[str, int] = Field(default_factory=dict)
    zarr_root: str = Field(default="")
    duckdb_path: str = Field(default="")
    checksums_path: str = Field(default="")
    data_root_exists: bool = Field(default=False)
    artifacts_present: dict[str, bool] = Field(
        default_factory=dict,
        description="{'lightgbm_final.txt', 'standardizer.json', 'mondrian_calibrator.json'} → exists",
    )


__all__ = [
    "CacheStatus",
    "CalibrationReport",
    "CredibleSetResult",
    "GraphFeatures",
    "PredictionSet",
    "ShapExplanation",
    "SpectralFeatures",
    "VCFRowInput",
]
