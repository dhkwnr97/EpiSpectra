"""FastMCP server — 7 typed tools per `docs/v2_05 §3.1`.

The LLM is NOT in the scientific prediction loop. PydanticAI orchestrates and
narrates; predictions come from M5 facade → M3 artifacts (LightGBM + Mondrian).

Per Context7 (fastmcp 2.7+): `@mcp.tool` (no parens) for simple registration;
pydantic BaseModel return types serialize automatically. `mcp.run()` for stdio
(Claude Desktop / local); `mcp.run(transport="http", host=, port=)` for remote.

Tool surface:

    1. score_variant         → PredictionSet
    2. find_credible_set     → CredibleSetResult
    3. spectral_features     → SpectralFeatures
    4. smooth_contact_graph  → GraphFeatures
    5. calibrate_predictions → CalibrationReport
    6. explain_features      → ShapExplanation
    7. cache_status          → CacheStatus
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Annotated

import numpy as np
import polars as pl
from fastmcp import FastMCP
from pydantic import Field

from epispectra.facade import (
    DEFAULT_FEATURES_PARQUET,
    ArtifactsNotFoundError,
    EpiSpectra,
)
from epispectra.shell.schemas import (
    CacheStatus,
    CalibrationReport,
    CredibleSetResult,
    GraphFeatures,
    PredictionSet,
    ShapExplanation,
    SpectralFeatures,
    VCFRowInput,
)
from epispectra.util.logging import get_logger
from epispectra.util.paths import ARTIFACTS_ROOT, DATA_ROOT

_LOG = get_logger(__name__)


def _build_facade() -> EpiSpectra:
    """Construct an `EpiSpectra` facade from environment variables.

    Honored env vars:
        EPISPECTRA_DATA_ROOT
        EPISPECTRA_ARTIFACTS_DIR
        EPISPECTRA_FEATURES_PARQUET
        ALPHAGENOME_API_KEY  (existing convention)
        EPISPECTRA_MODEL_VERSION
    """
    return EpiSpectra(
        data_root=Path(os.environ.get("EPISPECTRA_DATA_ROOT", str(DATA_ROOT))),
        artifacts_dir=Path(os.environ.get("EPISPECTRA_ARTIFACTS_DIR", str(ARTIFACTS_ROOT))),
        features_parquet=Path(
            os.environ.get(
                "EPISPECTRA_FEATURES_PARQUET",
                str(DEFAULT_FEATURES_PARQUET),
            )
        ),
        model_version=os.environ.get("EPISPECTRA_MODEL_VERSION", "alphagenome-1.0.2"),
    )


# Module-level singleton — fastmcp evaluates the decorated functions at import
# time, so the FastMCP object must exist before any @mcp.tool. The facade is
# also a singleton because lazy-load expects the same instance to be reused.
mcp: FastMCP = FastMCP(name="epispectra", version="0.5.0")
_FACADE: EpiSpectra = _build_facade()


@mcp.tool
def score_variant(
    vcf_row: Annotated[VCFRowInput, Field(description="One-variant input row.")],
    tissue: Annotated[str, Field(description="Tissue label, e.g. 'cortex', 'IMR-90'.")],
    disease: Annotated[str | None, Field(default=None)] = None,
) -> PredictionSet:
    """Score one variant through L1 → L6.

    Reads pre-computed features from the M2 parquet; falls back to a clear
    `FileNotFoundError` if the variant or tissue hasn't been featurized yet.
    """
    variant_id = vcf_row.to_variant_id()
    return _FACADE.score(variant_id, tissue=tissue, disease=disease)


@mcp.tool
def find_credible_set(
    locus: Annotated[str, Field(description="Locus identifier, e.g. 'chr1:12000000-13000000'.")],
    tissue: Annotated[str, Field(description="Tissue label.")],
) -> CredibleSetResult:
    """Return the L1a SuSiE-RSS credible set for a locus (v0.3.1).

    Currently raises NotImplementedError pending the M5-extension wiring of
    the R bridge (`epispectra.finemap.bridge.SusieRssBridge`) with pre-
    extracted (z, R) per locus. See `docs/known_caveats.md §M2.1` for the
    LD-mismatch caveat.
    """
    return _FACADE.find_credible_set(locus, tissue=tissue)


@mcp.tool
def spectral_features(
    variant_id: Annotated[str, Field(description="Canonical chr{N}_{pos}_{ref}_{alt}.")],
    tissue: Annotated[str, Field(description="Tissue label.")],
    modality: Annotated[
        str,
        Field(default="atac", description="Modality: atac / h3k27ac / h3k9ac / rna."),
    ] = "atac",
    window_bp: Annotated[int, Field(default=1_000_000, ge=1)] = 1_000_000,
) -> SpectralFeatures:
    """Return F_1..F_8 for the variant's 1 Mb window in this tissue/modality.

    Looks up the pre-computed values from the M2 feature parquet — does NOT
    recompute on the fly. If the (variant, tissue, modality) tuple is absent,
    returns a SpectralFeatures with all-None features and a `k_star=0` sentinel.
    """
    art = _FACADE.artifacts
    row = art.features_df.filter(
        (pl.col("variant_id") == variant_id) & (pl.col("tissue") == tissue)
    ).head(1)
    if row.height == 0:
        return SpectralFeatures(
            variant_id=variant_id,
            tissue=tissue,
            modality=modality,
            window_bp=window_bp,
            bin_size_bp=1000,
            k_star=0,
            f_bar=None,
        )

    prefix = f"dft_{modality}__"

    def _get(col_suffix: str) -> object:
        col = f"{prefix}{col_suffix}"
        return row[col][0] if col in row.columns else None

    return SpectralFeatures(
        variant_id=variant_id,
        tissue=tissue,
        modality=modality,
        window_bp=window_bp,
        bin_size_bp=1000,
        k_star=_optional_int(_get("k_star")) or 0,
        f_bar=_optional_float(_get("f_bar")),
        F_1=_optional_float(_get("F_1")),
        F_2=_optional_float(_get("F_2")),
        F_3=_optional_float(_get("F_3")),
        F_4=_optional_int(_get("F_4")),
        F_5=_optional_float(_get("F_5")),
        F_6=_optional_float(_get("F_6")),
        F_7=_optional_float(_get("F_7")),
        F_8=_optional_float(_get("F_8")),
    )


@mcp.tool
def smooth_contact_graph(
    variant_id: Annotated[str, Field()],
    tissue: Annotated[str, Field()],
    t: Annotated[float, Field(default=1.0, ge=0.0)] = 1.0,
    M: Annotated[int, Field(default=3, ge=0)] = 3,
) -> GraphFeatures:
    """Return graph-Laplacian features for the variant (cached from M2).

    Like `spectral_features`, this reads from the parquet rather than
    recomputing — the heat kernel was applied during feature assembly.
    """
    art = _FACADE.artifacts
    row = art.features_df.filter(
        (pl.col("variant_id") == variant_id) & (pl.col("tissue") == tissue)
    ).head(1)
    if row.height == 0:
        return GraphFeatures(
            variant_id=variant_id,
            tissue=tissue,
            dirichlet_energy=float("nan"),
            smoothed_2hop=float("nan"),
            smoothed_3hop=float("nan"),
            local_clustering_coef=0.0,
            chebyshev_order_M=M,
            diffusion_time_t=t,
        )

    return GraphFeatures(
        variant_id=variant_id,
        tissue=tissue,
        dirichlet_energy=float(row["graph__dirichlet_energy"][0]),
        smoothed_2hop=float(row["graph__smoothed_2hop"][0]),
        smoothed_3hop=float(row["graph__smoothed_3hop"][0]),
        local_clustering_coef=float(row["graph__local_clustering_coef"][0]),
        chebyshev_order_M=M,
        diffusion_time_t=t,
    )


@mcp.tool
def calibrate_predictions(
    alpha: Annotated[float, Field(default=0.10, gt=0.0, lt=1.0)] = 0.10,
    floor_factor: Annotated[float, Field(default=0.85, gt=0.0, le=1.0)] = 0.85,
) -> CalibrationReport:
    """Surface the Mondrian calibrator that's currently active.

    Returns the per-group quantile + audit-floor in a structured form.
    Does NOT re-fit the calibrator; for that, run
    `scripts/train_full_pipeline.py`.
    """
    art = _FACADE.artifacts
    mondrian = art.mondrian
    return CalibrationReport(
        alpha_mapie=float(mondrian.alpha),
        per_group_quantile={str(k): float(v) for k, v in mondrian.quantiles_.items()},
        per_group_coverage={},
        failing_groups=[],
        floor_factor=float(floor_factor),
        coverage_floor=float(floor_factor * (1.0 - alpha)),
    )


@mcp.tool
def explain_features(
    variant_id: Annotated[str, Field()],
    tissue: Annotated[str, Field()],
    top_k: Annotated[int, Field(default=10, ge=1)] = 10,
) -> ShapExplanation:
    """Compute SHAP attribution for one variant, aggregated per feature group.

    Loads the booster + the variant's feature row, then TreeExplainer + group
    aggregation. Per P4: the result is a CONTRIBUTION diagnostic, not a
    significance test. The `note` field is mandatory and surfaced verbatim.
    """
    from epispectra.models.shap_explain import (
        compute_shap_values,
        shap_per_feature,
        shap_per_feature_group,
    )

    art = _FACADE.artifacts
    row = art.features_df.filter(
        (pl.col("variant_id") == variant_id) & (pl.col("tissue") == tissue)
    ).head(1)
    if row.height == 0:
        raise FileNotFoundError(
            f"No pre-computed features for ({variant_id}, {tissue}) in "
            f"{_FACADE.features_parquet}. Run feature assembly first."
        )
    X = art.standardizer.transform(row.select(art.feature_columns)).to_numpy()
    shap_vals = compute_shap_values(art.booster, X)
    per_group = shap_per_feature_group(shap_vals, art.feature_columns)
    top = shap_per_feature(shap_vals, art.feature_columns, top_k=top_k)
    return ShapExplanation(
        variant_id=variant_id,
        tissue=tissue,
        per_group_abs_shap={k: float(v) for k, v in per_group.items()},
        top_k_features=[(name, float(mag)) for name, mag in top],
    )


@mcp.tool
def cache_status() -> CacheStatus:
    """Show AlphaGenome Zarr cache occupancy + manifest health."""
    return _FACADE.cache_status()


# ----- internal helpers -----


def _optional_float(value: object) -> float | None:
    if value is None:
        return None
    try:
        v = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return None if np.isnan(v) else v


def _optional_int(value: object) -> int | None:
    if value is None:
        return None
    try:
        v = int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return v


# ----- entry points -----


def main_stdio() -> None:
    """Run the MCP server over stdio (Claude Desktop, local stdio clients)."""
    _LOG.info("epispectra MCP server starting (stdio)")
    mcp.run()


def main_http(host: str = "127.0.0.1", port: int = 8765) -> None:
    """Run the MCP server over Streamable HTTP."""
    _LOG.info("epispectra MCP server starting (http, %s:%d)", host, port)
    mcp.run(transport="http", host=host, port=port)


# Re-export for `scripts/serve_mcp.py` and tests
__all__ = [
    "_FACADE",
    "ArtifactsNotFoundError",
    "_build_facade",
    "main_http",
    "main_stdio",
    "mcp",
]


if __name__ == "__main__":
    # Allows `python -m epispectra.shell.mcp_server --host 0.0.0.0 --port 8765`
    # which is the Dockerfile CMD. Hand-parsed argv (no typer dep at startup).
    import sys

    _host = "127.0.0.1"
    _port = 8765
    _stdio = False
    _i = 1
    while _i < len(sys.argv):
        _tok = sys.argv[_i]
        if _tok == "--stdio":
            _stdio = True
            _i += 1
        elif _tok == "--host" and _i + 1 < len(sys.argv):
            _host = sys.argv[_i + 1]
            _i += 2
        elif _tok == "--port" and _i + 1 < len(sys.argv):
            _port = int(sys.argv[_i + 1])
            _i += 2
        else:
            _LOG.warning("Ignoring unrecognized argv token: %s", _tok)
            _i += 1

    if _stdio:
        main_stdio()
    else:
        main_http(host=_host, port=_port)
