"""DFT multi-bigWig track manifest + 5-mark panel resolution (v0.3.4).

The DFT (L3) lens decomposes one 1D signal ``x_n`` per ``(tissue, mark)`` into
the eight Fourier features ``F_1..F_8`` (``docs/v3_02 §4``).  An advanced user
tuning EpiSpectra directly can feed the five representative ENCODE signals for a
cell line — four core (``atac``, ``H3K27ac``, ``H3K4me1``, ``H3K4me3``) plus
``CTCF`` — as **separate** DFT blocks.  Signals are never summed/averaged before
the DFT (that is a category error: each assay has its own unit, baseline and
biology).  Marks with no public bigWig for a given cell line become a NaN block
downstream (LightGBM 4.5.x routes NaN natively).

This module is the thin, testable seam between the CLI and the per-variant loop
in ``scripts/compute_features_for_all_variants.py``:

* ``parse_track_manifest`` reads a 3-column TSV (``modality``, ``mark``,
  ``bigwig_path``) into ``DftTrack`` records.
* ``resolve_dft_panel`` normalises either the manifest *or* the legacy single
  ``--bigwig`` shortcut into ``(panel_order, tracks_by_modality)`` — a fixed
  ordered mark list (the schema) plus the subset that actually has a bigWig.
  Panel marks absent from the map are NaN-filled by the caller, so the feature
  matrix carries the same ``dft_<mark>__*`` columns across every cell line.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import polars as pl

from epispectra.util.logging import get_logger

_LOG = get_logger(__name__)

# Fixed default DFT mark panel (the schema).  Order is significant: the caller
# iterates it to emit ``dft_<mark>__*`` blocks in a stable column order across
# all variants.  Overridable via ``--dft-panel`` for non-standard mark sets.
DFT_CANONICAL_MARKS: tuple[str, ...] = (
    "atac",
    "H3K27ac",
    "H3K4me1",
    "H3K4me3",
    "CTCF",
)

_REQUIRED_MANIFEST_COLUMNS: tuple[str, ...] = ("modality", "bigwig_path")


@dataclass(frozen=True)
class DftTrack:
    """One bigWig the DFT lens decomposes into a ``dft_<modality>__*`` block.

    Attributes
    ----------
    modality:
        Column-name token for the block (e.g. ``atac``, ``H3K27ac``). Must be
        unique within a run — it keys ``dft_per_modality``.
    mark:
        The ``(tissue, mark, chromosome)`` key used for the ``chrom_baseline``
        pad-value lookup (``docs/v2.1_03 §11.1``).  Defaults to
        ``modality.upper()`` when the manifest leaves it blank.
    bigwig_path:
        Path to the ``.bigWig`` / ``.bw`` file for this mark.
    """

    modality: str
    mark: str
    bigwig_path: Path


def parse_track_manifest(path: Path) -> list[DftTrack]:
    """Parse a tab-separated DFT track manifest into ``DftTrack`` records.

    Expected columns (header row required): ``modality``, ``bigwig_path`` and an
    optional ``mark``.  A blank/missing ``mark`` cell defaults to
    ``modality.upper()`` (so ``atac`` → ``ATAC``, matching the chrom_baseline
    convention).

    Raises
    ------
    ValueError
        If a required column is missing, the manifest is empty, a ``modality``
        or ``bigwig_path`` cell is blank, or a ``modality`` is duplicated.
    """
    df = pl.read_csv(path, separator="\t")
    missing = [c for c in _REQUIRED_MANIFEST_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(
            f"track manifest {path} is missing required column(s) {missing}; "
            f"found columns {df.columns}"
        )
    if df.height == 0:
        raise ValueError(f"track manifest {path} has no rows")

    has_mark_col = "mark" in df.columns
    tracks: list[DftTrack] = []
    seen: set[str] = set()
    for row in df.iter_rows(named=True):
        modality = str(row["modality"]).strip()
        raw_path = str(row["bigwig_path"]).strip()
        if not modality:
            raise ValueError(f"track manifest {path}: empty 'modality' cell")
        if not raw_path:
            raise ValueError(
                f"track manifest {path}: empty 'bigwig_path' for modality {modality!r}"
            )
        if modality in seen:
            raise ValueError(
                f"track manifest {path}: duplicate modality {modality!r} "
                "(each DFT block must be unique)"
            )
        seen.add(modality)

        mark_cell = str(row["mark"]).strip() if has_mark_col and row["mark"] is not None else ""
        mark = mark_cell if mark_cell else modality.upper()
        tracks.append(DftTrack(modality=modality, mark=mark, bigwig_path=Path(raw_path)))

    _LOG.info(
        "parsed %d DFT track(s) from %s: %s",
        len(tracks),
        path,
        [t.modality for t in tracks],
    )
    return tracks


def resolve_dft_panel(
    *,
    track_manifest: list[DftTrack] | None,
    bigwig: Path | None,
    bigwig_modality: str,
    mark: str | None,
    dft_panel: tuple[str, ...],
) -> tuple[list[str], dict[str, DftTrack]]:
    """Normalise the two DFT input modes into ``(panel_order, tracks_by_modality)``.

    Two mutually-exclusive sources, in priority order:

    1. **Track manifest** (multi-block): ``panel_order`` is the fixed
       ``dft_panel`` (default the canonical five), with any extra manifest-only
       modality appended so its block is still emitted.  ``tracks_by_modality``
       holds only the marks that actually have a bigWig; panel marks absent from
       it are NaN-filled by the caller.  This keeps the ``dft_<mark>__*`` column
       set identical across cell lines.
    2. **Single ``--bigwig``** (legacy 1-block shortcut): ``panel_order`` is just
       ``[bigwig_modality]`` so the output schema is unchanged from the
       pre-multi-track behaviour.

    With neither source (``--skip-dft``), returns ``([], {})``.
    """
    if track_manifest:
        tracks_by_modality = {t.modality: t for t in track_manifest}
        panel_order = list(dft_panel)
        for modality in tracks_by_modality:
            if modality not in panel_order:
                panel_order.append(modality)
        _LOG.info(
            "DFT panel (manifest mode): %s; tracks provided for %s",
            panel_order,
            sorted(tracks_by_modality),
        )
        return panel_order, tracks_by_modality

    if bigwig is not None:
        resolved_mark = mark if mark else bigwig_modality.upper()
        track = DftTrack(modality=bigwig_modality, mark=resolved_mark, bigwig_path=bigwig)
        _LOG.info("DFT panel (single-bigwig mode): [%s]", bigwig_modality)
        return [bigwig_modality], {bigwig_modality: track}

    return [], {}
