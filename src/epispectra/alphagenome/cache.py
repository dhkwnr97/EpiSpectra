r"""Zarr cache for AlphaGenome inferences (`docs/v2_03 §11.3`).

Cache key: `(model_version, variant_id, tissue, modality)`. Storage layout:

```
interim/zarr/alphagenome_cache/
  {model_version}/
    {variant_id}/
      {tissue}/
        rna_seq.zarr
        atac.zarr
        chip_histone.zarr
        contact_maps.zarr
```

Each Zarr store holds a modality-specific AlphaGenome REF/ALT effect array.
For nonnegative tracks (`rna_seq`, `atac`, `chip_histone`) this is
`log2(ALT+1) - log2(REF+1)`; for normalized `contact` maps this is `ALT-REF`.
We never apply `sigmoid`; L5 consumes modality-qualified effect arrays.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
import zarr

from epispectra.alphagenome.modalities import (
    CANONICAL_AG_MODALITIES,
    validate_modalities,
    validate_modality,
)
from epispectra.util.logging import get_logger
from epispectra.util.paths import ALPHAGENOME_CACHE_ROOT

if TYPE_CHECKING:
    from epispectra.alphagenome.client import AlphaGenomeClient

_LOG = get_logger(__name__)

FloatArray = npt.NDArray[np.float32 | np.float64]


def zarr_store_for(
    variant_id: str,
    tissue: str,
    model_version: str,
    modality: str,
    root: Path = ALPHAGENOME_CACHE_ROOT,
) -> Path:
    r"""Re-export of `epispectra.util.paths.zarr_path_for` for explicit naming.

    Returns the canonical Zarr-store path. Validates `modality` against
    `{"rna_seq", "atac", "chip_histone", "contact_maps"}`.
    """
    modality = validate_modality(modality)
    safe_tissue = tissue.replace(" ", "_")
    return root / model_version / variant_id / safe_tissue / f"{modality}.zarr"


def cache_exists(
    variant_id: str,
    tissue: str,
    model_version: str,
    modality: str,
    root: Path = ALPHAGENOME_CACHE_ROOT,
    cache_schema: str = "effect_only",
) -> bool:
    r"""True if the requested AlphaGenome cache entry exists."""
    if cache_schema in {"ref_alt_delta", "case_a_ref_alt_delta"}:
        resolved_schema = "case_a_ref_alt_delta"
    elif cache_schema in {"delta_only", "effect_only"}:
        resolved_schema = "effect_only"
    else:
        raise ValueError(
            "cache_schema must be one of "
            "{'ref_alt_delta', 'case_a_ref_alt_delta', 'delta_only', 'effect_only'}, "
            f"got {cache_schema!r}"
        )

    path = zarr_store_for(variant_id, tissue, model_version, modality, root)
    if not path.exists():
        return False

    try:
        if resolved_schema == "case_a_ref_alt_delta":
            group: Any = zarr.open_group(str(path), mode="r")
            for key in ("ref", "alt", "delta"):
                if key not in group:
                    return False
                if int(group[key].size) <= 0:
                    return False
            return True

        arr: Any = zarr.open_array(str(path), mode="r")
        return int(arr.size) > 0

    except (KeyError, ValueError, FileNotFoundError):
        return False


def write_zarr_array(
    array: FloatArray,
    variant_id: str,
    tissue: str,
    model_version: str,
    modality: str,
    root: Path = ALPHAGENOME_CACHE_ROOT,
    chunks: tuple[int, ...] | None = None,
) -> Path:
    r"""Write a numpy array to the canonical Zarr-store path.

    The array is cast to `float32` to halve disk usage versus float64; effect
    values comfortably fit in float32 dynamic range.

    Compressor: Blosc with zstd, clevel=3, bit-shuffle (Context7 zarr v2 docs).
    """
    path = zarr_store_for(variant_id, tissue, model_version, modality, root)
    path.parent.mkdir(parents=True, exist_ok=True)
    arr32 = array.astype(np.float32, copy=False)
    z: Any = zarr.create_array(
        store=str(path),
        shape=arr32.shape,
        chunks=chunks if chunks is not None else arr32.shape,
        dtype="float32",
        overwrite=True,
    )
    z[...] = arr32
    _LOG.debug(
        "Zarr wrote %s shape=%s nbytes=%d",
        path,
        arr32.shape,
        arr32.nbytes,
    )
    return path


def write_case_a_zarr_group(
    bundle: dict[str, FloatArray],
    variant_id: str,
    tissue: str,
    model_version: str,
    modality: str,
    root: Path = ALPHAGENOME_CACHE_ROOT,
    chunks: tuple[int, ...] | None = None,
) -> Path:
    r"""Write REF, ALT, and delta/logFC arrays into one modality Zarr group."""
    path = zarr_store_for(variant_id, tissue, model_version, modality, root)
    path.mkdir(parents=True, exist_ok=True)

    group: Any = zarr.open_group(str(path), mode="w")

    for key in ("ref", "alt", "delta"):
        if key not in bundle:
            raise KeyError(f"Case A bundle for {modality!r} missing key {key!r}")

        arr32 = np.asarray(bundle[key], dtype=np.float32)
        z = group.create_array(
            name=key,
            shape=arr32.shape,
            chunks=chunks if chunks is not None else arr32.shape,
            dtype="float32",
            overwrite=True,
        )
        z[...] = arr32

    group.attrs.update(
        {
            "cache_schema": "case_a_ref_alt_delta",
            "variant_id": variant_id,
            "tissue": tissue,
            "model_version": model_version,
            "modality": modality,
            "delta_definition": (
                "log2(ALT+1)-log2(REF+1) for rna_seq/atac/chip_histone; "
                "ALT-REF for contact_maps"
            ),
        }
    )

    _LOG.debug("Case A Zarr wrote %s", path)
    return path


def read_case_a_zarr_group(
    variant_id: str,
    tissue: str,
    model_version: str,
    modality: str,
    root: Path = ALPHAGENOME_CACHE_ROOT,
) -> dict[str, npt.NDArray[np.float32]]:
    r"""Read REF, ALT, and delta/logFC arrays from one modality Zarr group."""
    path = zarr_store_for(variant_id, tissue, model_version, modality, root)
    if not path.exists():
        raise FileNotFoundError(f"Zarr cache miss: {path}")

    group: Any = zarr.open_group(str(path), mode="r")
    return {
        "ref": np.asarray(group["ref"][...], dtype=np.float32),
        "alt": np.asarray(group["alt"][...], dtype=np.float32),
        "delta": np.asarray(group["delta"][...], dtype=np.float32),
    }


def read_zarr_array(
    variant_id: str,
    tissue: str,
    model_version: str,
    modality: str,
    root: Path = ALPHAGENOME_CACHE_ROOT,
) -> npt.NDArray[np.float32]:
    r"""Read a cached AlphaGenome inference back to a numpy array (float32)."""
    path = zarr_store_for(variant_id, tissue, model_version, modality, root)
    if not path.exists():
        raise FileNotFoundError(f"Zarr cache miss: {path}")
    z: Any = zarr.open_array(str(path), mode="r")
    return np.asarray(z[...], dtype=np.float32)


def read_or_compute(
    client: AlphaGenomeClient,
    variant_id: str,
    tissue: str,
    modalities: tuple[str, ...] = CANONICAL_AG_MODALITIES,
    root: Path = ALPHAGENOME_CACHE_ROOT,
    cache_schema: str = "effect_only",
) -> dict[str, npt.NDArray[np.float32]] | dict[str, dict[str, npt.NDArray[np.float32]]]:
    r"""Cache-aware AlphaGenome inference.

    cache_schema:
        - "effect_only": legacy single-array modality cache.
        - "case_a_ref_alt_delta": Zarr group per modality containing ref, alt, delta.
    """
    modalities = validate_modalities(modalities)
    model_version = client.model_version

    if cache_schema in {"ref_alt_delta", "case_a_ref_alt_delta"}:
        resolved_schema = "case_a_ref_alt_delta"
    elif cache_schema in {"delta_only", "effect_only"}:
        resolved_schema = "effect_only"
    else:
        raise ValueError(
            "cache_schema must be one of "
            "{'ref_alt_delta', 'case_a_ref_alt_delta', 'delta_only', 'effect_only'}, "
            f"got {cache_schema!r}"
        )

    misses = tuple(
        m
        for m in modalities
        if not cache_exists(
            variant_id,
            tissue,
            model_version,
            m,
            root,
            cache_schema=resolved_schema,
        )
    )

    if resolved_schema == "case_a_ref_alt_delta":
        out_case_a: dict[str, dict[str, npt.NDArray[np.float32]]] = {}

        if misses:
            _LOG.info(
                "AG Case A cache miss %s @ %s - calling API for %s",
                variant_id,
                tissue,
                ",".join(misses),
            )
            fresh = client.infer(
                variant_id,
                tissue,
                modalities=misses,
                return_case_a=True,
            )
            for modality, bundle in fresh.items():
                write_case_a_zarr_group(
                    bundle,
                    variant_id,
                    tissue,
                    model_version,
                    modality,
                    root,
                )
                out_case_a[modality] = bundle

        for modality in modalities:
            if modality not in out_case_a:
                out_case_a[modality] = read_case_a_zarr_group(
                    variant_id,
                    tissue,
                    model_version,
                    modality,
                    root,
                )

        return out_case_a

    out: dict[str, npt.NDArray[np.float32]] = {}

    if misses:
        _LOG.info(
            "AG cache miss %s @ %s - calling API for %s",
            variant_id,
            tissue,
            ",".join(misses),
        )
        fresh = client.infer(variant_id, tissue, modalities=misses)
        for modality, array in fresh.items():
            write_zarr_array(array, variant_id, tissue, model_version, modality, root)
            out[modality] = array

    for modality in modalities:
        if modality not in out:
            out[modality] = read_zarr_array(
                variant_id,
                tissue,
                model_version,
                modality,
                root,
            )

    return out
