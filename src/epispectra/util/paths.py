"""Canonical filesystem paths per `docs/v2_03 §11`.

All downstream code must use these constants rather than literal strings so
that the directory layout is single-source-of-truth.
"""

from __future__ import annotations

from pathlib import Path

DATA_ROOT: Path = Path("epispectra_data")
RAW_ROOT: Path = DATA_ROOT / "raw"
INTERIM_ROOT: Path = DATA_ROOT / "interim"
PROCESSED_ROOT: Path = DATA_ROOT / "processed"
ARTIFACTS_ROOT: Path = DATA_ROOT / "artifacts"
MANIFESTS_ROOT: Path = Path("manifests")

ALPHAGENOME_CACHE_ROOT: Path = INTERIM_ROOT / "zarr" / "alphagenome_cache"
# v0.3.3 "Tier S": cache of AlphaGenome score_variant() scalar outputs
# (raw_score + quantile_score per track), distinct from the ref/alt/delta Zarr
# cache above (which AGW still consumes).
AG_SCORES_CACHE_ROOT: Path = INTERIM_ROOT / "ag_scores_cache"
DUCKDB_PATH: Path = INTERIM_ROOT / "duckdb" / "epispectra.duckdb"

CHROM_BASELINE_PARQUET: Path = INTERIM_ROOT / "boundary" / "chrom_baseline.parquet"
BOUNDARY_AUDIT_DIR: Path = MANIFESTS_ROOT / "boundary_audit"
SIGNAL_CACHE_ROOT: Path = INTERIM_ROOT / "signal_cache"
FINEMAP_FITS_PARQUET: Path = PROCESSED_ROOT / "finemap" / "fits.parquet"
FINEMAP_LD_DIR: Path = PROCESSED_ROOT / "finemap" / "ld"
GPW_FEATURES_PARQUET: Path = PROCESSED_ROOT / "wavelet" / "gpw.parquet"
AGW_FEATURES_PARQUET: Path = PROCESSED_ROOT / "wavelet" / "agw.parquet"
RESULTS_ROOT: Path = Path("results")
REPORTS_ROOT: Path = Path("reports")

_ALLOWED_MODALITIES: frozenset[str] = frozenset({"rna", "atac", "h3k27ac", "contact"})


def zarr_path_for(
    variant_id: str,
    tissue: str,
    model_version: str,
    modality: str,
    root: Path = ALPHAGENOME_CACHE_ROOT,
) -> Path:
    """Return the canonical Zarr store path per `docs/v2_03 §11.3`.

    Layout
    ------
    `{root}/{model_version}/{variant_id}/{tissue}/{modality}.zarr`

    Parameters
    ----------
    variant_id:
        Canonical `chr{N}_{pos}_{ref}_{alt}` identifier (GRCh38, 1-based).
    tissue:
        Tissue label as it appears in `epigenome_signal.tissue`.
    model_version:
        Pinned AlphaGenome model version string; cache invalidates on change.
    modality:
        One of {"rna", "atac", "h3k27ac", "contact"}.

    Raises
    ------
    ValueError
        If `modality` is not in the allowed set.
    """
    if modality not in _ALLOWED_MODALITIES:
        raise ValueError(f"modality must be one of {sorted(_ALLOWED_MODALITIES)}, got {modality!r}")
    return root / model_version / variant_id / tissue / f"{modality}.zarr"
