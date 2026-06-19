r"""Cache for AlphaGenome ``score_variant`` outputs (v0.3.3 "Tier S").

This is a *second*, small cache alongside the ref/alt/delta Zarr cache in
``cache.py``. The Zarr cache holds the full ``(B_m bins x K_m tracks)`` δ_m
arrays that AGW (L2b) consumes; this cache holds the position-collapsed scalar
scores (``raw_score`` + GnomAD-background ``quantile_score`` per track) that the
L5 model consumes directly via ``features/assemble.py``.

Storage layout::

    interim/ag_scores_cache/
      {model_version}/
        _schema/
          {tissue}.json          # ordered Tier S column list (fixed schema)
        {variant_id}/
          {tissue}.parquet       # tidy rows (see client.TIER_S_SCORE_COLUMNS)

The per-tissue schema manifest guarantees the same "schema-stability" invariant
that the old ``_ag_columns`` block had: every variant emits the *same* set of
``ag__*`` columns (NaN-filled when a track is missing), so shard merges stay a
cheap vertical concat.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

import polars as pl

from epispectra.alphagenome.modalities import CANONICAL_AG_MODALITIES, validate_modalities
from epispectra.util.logging import get_logger
from epispectra.util.paths import AG_SCORES_CACHE_ROOT

if TYPE_CHECKING:
    from epispectra.alphagenome.client import AlphaGenomeClient

_LOG = get_logger(__name__)

# The two value suffixes appended to each Tier S ``col_base``.
_VALUE_SUFFIXES: tuple[str, ...] = ("__raw", "__quantile")


def _safe_tissue(tissue: str) -> str:
    return tissue.replace(" ", "_")


def score_path_for(
    variant_id: str,
    tissue: str,
    model_version: str,
    root: Path = AG_SCORES_CACHE_ROOT,
) -> Path:
    r"""Canonical per-(variant, tissue) Tier S score parquet path."""
    return root / model_version / variant_id / f"{_safe_tissue(tissue)}.parquet"


def schema_manifest_path(
    tissue: str,
    model_version: str,
    root: Path = AG_SCORES_CACHE_ROOT,
) -> Path:
    r"""Canonical per-tissue Tier S schema-manifest JSON path."""
    return root / model_version / "_schema" / f"{_safe_tissue(tissue)}.json"


def scores_exist(
    variant_id: str,
    tissue: str,
    model_version: str,
    root: Path = AG_SCORES_CACHE_ROOT,
) -> bool:
    r"""True if a non-empty Tier S score parquet exists for this pair."""
    path = score_path_for(variant_id, tissue, model_version, root)
    return path.exists() and path.stat().st_size > 0


def write_scores(
    scores_df: pl.DataFrame,
    variant_id: str,
    tissue: str,
    model_version: str,
    root: Path = AG_SCORES_CACHE_ROOT,
) -> Path:
    r"""Persist a tidy Tier S score frame for one (variant, tissue)."""
    path = score_path_for(variant_id, tissue, model_version, root)
    path.parent.mkdir(parents=True, exist_ok=True)
    scores_df.write_parquet(path, compression="zstd")
    _LOG.debug("Tier S scores wrote %s (%d rows)", path, scores_df.height)
    return path


def read_scores(
    variant_id: str,
    tissue: str,
    model_version: str,
    root: Path = AG_SCORES_CACHE_ROOT,
) -> pl.DataFrame:
    r"""Read the cached tidy Tier S score frame for one (variant, tissue)."""
    path = score_path_for(variant_id, tissue, model_version, root)
    if not path.exists():
        raise FileNotFoundError(f"Tier S score cache miss: {path}")
    return pl.read_parquet(path)


def read_or_compute_scores(
    client: AlphaGenomeClient,
    variant_id: str,
    tissue: str,
    modalities: tuple[str, ...] = CANONICAL_AG_MODALITIES,
    root: Path = AG_SCORES_CACHE_ROOT,
) -> pl.DataFrame:
    r"""Cache-aware AlphaGenome variant scoring (Tier S).

    Returns the cached tidy score frame when present, else calls
    ``client.score`` and writes the result before returning it.
    """
    modalities = validate_modalities(modalities)
    model_version = client.model_version

    if scores_exist(variant_id, tissue, model_version, root):
        return read_scores(variant_id, tissue, model_version, root)

    _LOG.info("Tier S score cache miss %s @ %s - calling score_variant", variant_id, tissue)
    scores_df = client.score(variant_id, tissue, modalities=modalities)
    write_scores(scores_df, variant_id, tissue, model_version, root)
    return scores_df


def expand_schema(col_bases: set[str]) -> list[str]:
    r"""Expand each ``col_base`` into its ``__raw`` and ``__quantile`` columns.

    Sorted for determinism so the assembled feature matrix has a stable,
    reproducible column order across runs.
    """
    return sorted(f"{base}{suffix}" for base in col_bases for suffix in _VALUE_SUFFIXES)


def write_schema_manifest(
    columns: list[str],
    tissue: str,
    model_version: str,
    root: Path = AG_SCORES_CACHE_ROOT,
) -> Path:
    r"""Persist the ordered Tier S column list for a tissue."""
    path = schema_manifest_path(tissue, model_version, root)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"tissue": tissue, "model_version": model_version, "columns": columns}
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    _LOG.info("Tier S schema manifest wrote %s (%d columns)", path, len(columns))
    return path


def read_schema_manifest(
    tissue: str,
    model_version: str,
    root: Path = AG_SCORES_CACHE_ROOT,
) -> list[str] | None:
    r"""Read the ordered Tier S column list for a tissue, or ``None`` if absent."""
    path = schema_manifest_path(tissue, model_version, root)
    if not path.exists():
        return None
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [str(c) for c in raw["columns"]]


def build_schema_from_cache(
    tissue: str,
    model_version: str,
    root: Path = AG_SCORES_CACHE_ROOT,
) -> list[str]:
    r"""Derive the Tier S schema by unioning ``col_base`` across cached parquets.

    The track set is identical for every variant of a tissue (it is fixed by the
    tissue's ontology CURIEs), so the union over all cached variants equals the
    per-variant column set. Used when no manifest has been written yet.
    """
    version_root = root / model_version
    safe_tissue = _safe_tissue(tissue)
    col_bases: set[str] = set()
    n_files = 0
    if version_root.exists():
        for parquet in version_root.glob(f"*/{safe_tissue}.parquet"):
            try:
                col = pl.read_parquet(parquet, columns=["col_base"])
            except Exception as exc:
                # Skip an unreadable shard but keep building from the rest.
                _LOG.warning("skipping unreadable Tier S score parquet %s: %s", parquet, exc)
                continue
            col_bases.update(str(v) for v in col["col_base"].to_list())
            n_files += 1
    _LOG.info(
        "Built Tier S schema for tissue=%s from %d cached parquets: %d col_bases",
        tissue,
        n_files,
        len(col_bases),
    )
    return expand_schema(col_bases)


def load_or_build_schema(
    tissue: str,
    model_version: str,
    root: Path = AG_SCORES_CACHE_ROOT,
) -> list[str]:
    r"""Return the tissue's Tier S schema from the manifest, building it from the
    cache (and persisting the manifest) when the manifest is absent.
    """
    manifest = read_schema_manifest(tissue, model_version, root)
    if manifest is not None:
        return manifest
    columns = build_schema_from_cache(tissue, model_version, root)
    if columns:
        write_schema_manifest(columns, tissue, model_version, root)
    else:
        _LOG.warning(
            "Tier S schema for tissue=%s is empty (no cached scores under %s)",
            tissue,
            root / model_version,
        )
    return columns
