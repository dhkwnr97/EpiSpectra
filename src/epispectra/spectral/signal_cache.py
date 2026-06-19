"""On-disk cache of per-variant binned signals (N=1000 float32 vectors).

Why a cache?  The DFT pipeline reads a BigWig once per variant per tissue
and produces an N=1000 vector inside the variant loop of
``scripts/compute_features_for_all_variants.py``.  The vector is immediately
consumed for the eight DFT features and then discarded.  Two v2.1 sanity
checks need it back later:

* **P3** (``permutation_test_f1``) shuffles the bin order and recomputes F_1
  per variant per tissue — requires the raw signal.
* **P3b** (``padding_contribution_check``) replaces the in-bounds bins with
  the pad value and recomputes F_1 — same raw signal needed.

Persisting one ``.npy`` per ``(tissue, modality, variant_id)`` is the
cheapest way to make these checks usable across runs without re-reading the
BigWig and without keeping every signal in RAM simultaneously.

Layout
------
``SIGNAL_CACHE_ROOT / {tissue} / {modality} / {variant_id}.npy``

The path is deterministic so sanity-time loaders can enumerate or look up
without an index parquet.  Missing entries simply return ``None`` so the
sanity input assembler can record a degraded run with the same "log every
N/A reason explicitly" provenance discipline that drives the rest of the
checks.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import numpy.typing as npt

from epispectra.util.logging import get_logger
from epispectra.util.paths import SIGNAL_CACHE_ROOT

_LOG = get_logger(__name__)

FloatArray = npt.NDArray[np.floating]


def _variant_path(
    tissue: str,
    modality: str,
    variant_id: str,
    root: Path,
) -> Path:
    return root / tissue / modality / f"{variant_id}.npy"


def write_signal(
    tissue: str,
    modality: str,
    variant_id: str,
    signal: FloatArray,
    root: Path = SIGNAL_CACHE_ROOT,
) -> Path:
    """Persist one variant's binned signal as ``.npy``.

    Parent directories are created lazily.  Returns the canonical path so
    callers can log it.  Overwrites silently if the file already exists —
    the variant loop is idempotent, so a re-run with the same seed produces
    the same bytes.
    """
    path = _variant_path(tissue, modality, variant_id, root)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, np.asarray(signal, dtype=np.float32), allow_pickle=False)
    return path


def load_signal(
    tissue: str,
    modality: str,
    variant_id: str,
    root: Path = SIGNAL_CACHE_ROOT,
) -> FloatArray | None:
    """Return the cached signal or ``None`` if not present.

    Sanity-time callers treat ``None`` as "this variant was not cached"
    rather than raising; the assembler logs the miss into the run record so
    a degraded run is auditable instead of silently failing.
    """
    path = _variant_path(tissue, modality, variant_id, root)
    if not path.exists():
        return None
    return np.load(path, allow_pickle=False)


def iter_cached_variants(
    tissue: str,
    modality: str,
    root: Path = SIGNAL_CACHE_ROOT,
) -> Iterator[tuple[str, Path]]:
    """Yield ``(variant_id, path)`` for every cached entry in (tissue, modality).

    Used by ``sanity_inputs.build_sanity_inputs_from_train`` to construct
    the per-tissue ``signals_per_tissue`` list without first reading the
    features parquet (cache enumeration is the source of truth for "which
    variants do we have signals for").
    """
    dir_path = root / tissue / modality
    if not dir_path.exists():
        return
    for npy_path in sorted(dir_path.glob("*.npy")):
        yield npy_path.stem, npy_path


def clear_cache(
    tissue: str,
    modality: str,
    root: Path = SIGNAL_CACHE_ROOT,
) -> int:
    """Delete every cached signal for (tissue, modality); return the count.

    Used by re-runs of M2 that need a clean slate before populating new
    signals.  Leaves the empty directory in place so callers can pre-create
    parents without checking existence.
    """
    dir_path = root / tissue / modality
    if not dir_path.exists():
        return 0
    n = 0
    for npy_path in dir_path.glob("*.npy"):
        npy_path.unlink()
        n += 1
    _LOG.info("cleared %d cached signals under %s", n, dir_path)
    return n
