r"""Zarr cache for AlphaGenome inferences (`docs/v2_03 §11.3`).

Cache key: `(model_version, variant_id, tissue, modality)`. Storage layout:

```
interim/zarr/alphagenome_cache/
  {model_version}/
    {variant_id}/
      {tissue}/
        rna.zarr
        atac.zarr
        h3k27ac.zarr
        contact.zarr
```

Each Zarr store holds the **log-fold-change** array (`log2(ALT+1) - log2(REF+1)`)
per `docs/v2_04 §1 P5`. We never apply `sigmoid`; raw logFC is what L5 consumes.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import zarr

from epispectra.util.logging import get_logger
from epispectra.util.paths import ALPHAGENOME_CACHE_ROOT, zarr_path_for

if TYPE_CHECKING:
    from epispectra.alphagenome.client import AlphaGenomeClient

_LOG = get_logger(__name__)


def zarr_store_for(
    variant_id: str,
    tissue: str,
    model_version: str,
    modality: str,
    root: Path = ALPHAGENOME_CACHE_ROOT,
) -> Path:
    r"""Re-export of `epispectra.util.paths.zarr_path_for` for explicit naming.

    Returns the canonical Zarr-store path. Validates `modality` against
    `{"rna", "atac", "h3k27ac", "contact"}`.
    """
    return zarr_path_for(variant_id, tissue, model_version, modality, root)


def cache_exists(
    variant_id: str,
    tissue: str,
    model_version: str,
    modality: str,
    root: Path = ALPHAGENOME_CACHE_ROOT,
) -> bool:
    r"""`True` if the Zarr store for the key already exists and is non-empty."""
    path = zarr_store_for(variant_id, tissue, model_version, modality, root)
    if not path.exists():
        return False
    try:
        arr = zarr.open(str(path), mode="r")
        return int(arr.size) > 0  # type: ignore[union-attr]
    except (zarr.errors.GroupNotFoundError, KeyError, ValueError):
        return False


def write_zarr_array(
    array: np.ndarray,
    variant_id: str,
    tissue: str,
    model_version: str,
    modality: str,
    root: Path = ALPHAGENOME_CACHE_ROOT,
    chunks: tuple[int, ...] | None = None,
) -> Path:
    r"""Write a numpy array to the canonical Zarr-store path.

    The array is cast to `float32` to halve disk usage versus float64; logFC
    values comfortably fit in float32 dynamic range.

    Compressor: Blosc with zstd, clevel=3, bit-shuffle (Context7 zarr v2 docs).
    """
    path = zarr_store_for(variant_id, tissue, model_version, modality, root)
    path.parent.mkdir(parents=True, exist_ok=True)
    arr32 = array.astype(np.float32, copy=False)
    z = zarr.open(
        str(path),
        mode="w",
        shape=arr32.shape,
        chunks=chunks if chunks is not None else arr32.shape,
        dtype="float32",
    )
    z[...] = arr32
    _LOG.debug(
        "Zarr wrote %s shape=%s nbytes=%d",
        path, arr32.shape, arr32.nbytes,
    )
    return path


def read_zarr_array(
    variant_id: str,
    tissue: str,
    model_version: str,
    modality: str,
    root: Path = ALPHAGENOME_CACHE_ROOT,
) -> np.ndarray:
    r"""Read a cached AlphaGenome inference back to a numpy array (float32)."""
    path = zarr_store_for(variant_id, tissue, model_version, modality, root)
    if not path.exists():
        raise FileNotFoundError(f"Zarr cache miss: {path}")
    z = zarr.open(str(path), mode="r")
    return np.asarray(z[...], dtype=np.float32)  # type: ignore[index]


def read_or_compute(
    client: AlphaGenomeClient,
    variant_id: str,
    tissue: str,
    modalities: tuple[str, ...] = ("rna", "atac", "h3k27ac", "contact"),
    root: Path = ALPHAGENOME_CACHE_ROOT,
) -> dict[str, np.ndarray]:
    r"""Cache-aware AlphaGenome inference.

    For each modality, return the cached array if present; otherwise call the
    AlphaGenome API exactly once per (variant, tissue) and split the result
    into per-modality arrays before writing each to its own Zarr store.

    Parameters
    ----------
    client:
        An initialized `AlphaGenomeClient` (lazily constructed in `batch.py`).
    variant_id:
        Canonical `chr{N}_{pos}_{ref}_{alt}` (GRCh38, 1-based).
    tissue:
        Tissue label whose ontology terms are in `configs/tissue_ontology.yaml`.
    modalities:
        Subset of `{"rna", "atac", "h3k27ac", "contact"}` to ensure cached.
    root:
        Cache root, default `ALPHAGENOME_CACHE_ROOT`.

    Returns
    -------
    dict[str, np.ndarray]
        Per-modality logFC arrays. Shape depends on AlphaGenome's positional
        binning and the number of tracks returned for the ontology term set.
    """
    model_version = client.model_version

    # Which modalities are cache misses?
    misses = tuple(
        m for m in modalities
        if not cache_exists(variant_id, tissue, model_version, m, root)
    )
    out: dict[str, np.ndarray] = {}

    if misses:
        _LOG.info(
            "AG cache miss %s @ %s - calling API for %s",
            variant_id, tissue, ",".join(misses),
        )
        fresh = client.infer(variant_id, tissue, modalities=misses)
        for modality, array in fresh.items():
            write_zarr_array(array, variant_id, tissue, model_version, modality, root)
            out[modality] = array

    for modality in modalities:
        if modality not in out:
            out[modality] = read_zarr_array(variant_id, tissue, model_version, modality, root)

    return out
