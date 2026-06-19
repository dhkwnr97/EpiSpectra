"""Chromosome-boundary helpers for fixed-length spectral windows.

The DFT lens must keep a fixed bin count across variants.  Near chromosome
ends, we therefore read the in-chromosome part and account for the missing
part as explicit padding rather than shifting the variant-centered window.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import pyBigWig  # type: ignore[import-untyped]


@dataclass(frozen=True)
class SafeWindow:
    """A chromosome-safe DFT window plus fixed-length padding metadata.

    The ``pad_baseline`` / ``pad_strategy`` fields realise the v2.1
    fallback chain (chrom_baseline -> in-bounds mean -> 0.0).  When the
    caller supplies a finite ``chrom_baseline`` to ``safe_dft_window``,
    ``pad_baseline`` carries that value and ``pad_strategy`` is
    ``"chrom_baseline"``.  Otherwise ``pad_baseline`` is NaN and
    ``pad_strategy`` is ``"inbounds_mean"``; the caller must replace the NaN
    with the actual in-bounds mean after the BigWig signal is read
    (B7 is a model input and must be finite).
    """

    chrom: str
    start: int
    end: int
    n_bins_total: int
    n_bins_inbounds: int
    pad_left_bins: int
    pad_right_bins: int
    truncated_left: bool
    truncated_right: bool
    coverage_frac: float
    dist_left_bp: int
    dist_right_bp: int
    dist_telomere_bp: int
    pad_baseline: float
    pad_strategy: str


def load_chrom_sizes_from_bigwig(bigwig_path: Path) -> dict[str, int]:
    """Return chromosome lengths from a BigWig header."""
    bw = pyBigWig.open(str(bigwig_path))
    try:
        return {str(chrom): int(length) for chrom, length in bw.chroms().items()}
    finally:
        bw.close()


def _resolve_chrom(chrom: str, chrom_sizes: dict[str, int]) -> str:
    if chrom in chrom_sizes:
        return chrom
    alt = chrom.removeprefix("chr") if chrom.startswith("chr") else f"chr{chrom}"
    if alt in chrom_sizes:
        return alt
    raise ValueError(
        f"chromosome {chrom!r} not found in chromosome sizes "
        f"(available: {sorted(chrom_sizes)[:10]})"
    )


def safe_dft_window(
    chrom: str,
    pos: int,
    window_bp: int,
    bin_size_bp: int,
    chrom_sizes: dict[str, int],
    chrom_baseline: float | None = None,
) -> SafeWindow:
    """Build a variant-centered DFT window clipped to chromosome bounds.

    The returned in-bounds interval is always divisible by ``bin_size_bp``.
    Missing bins are represented as left/right padding so downstream DFT input
    length remains ``window_bp // bin_size_bp`` for every variant.

    Parameters
    ----------
    chrom_baseline:
        Optional pre-resolved chromosome-wide trimmed-mean baseline for the
        (tissue, mark, chromosome) of this variant.  When finite, it
        determines the pad value and ``pad_strategy="chrom_baseline"``.
        When ``None`` or NaN, ``pad_strategy="inbounds_mean"`` and the
        caller must compute the in-bounds mean after reading the signal.
    """
    if window_bp <= 0:
        raise ValueError(f"window_bp must be positive, got {window_bp}")
    if bin_size_bp <= 0:
        raise ValueError(f"bin_size_bp must be positive, got {bin_size_bp}")
    if window_bp % bin_size_bp != 0:
        raise ValueError(
            f"window_bp ({window_bp}) must be divisible by bin_size_bp ({bin_size_bp})"
        )
    if pos < 0:
        raise ValueError(f"pos must be non-negative, got {pos}")

    resolved_chrom = _resolve_chrom(chrom, chrom_sizes)
    chrom_len = int(chrom_sizes[resolved_chrom])
    if chrom_len <= 0:
        raise ValueError(f"chromosome {resolved_chrom!r} has non-positive length {chrom_len}")

    half_bp = window_bp // 2
    raw_start = pos - half_bp
    raw_end = raw_start + window_bp

    clipped_start = max(0, raw_start)
    clipped_end = min(chrom_len, raw_end)
    if clipped_end <= clipped_start:
        raise ValueError(
            f"empty DFT window after clipping: {resolved_chrom}:{clipped_start}-{clipped_end}"
        )

    # Keep the original variant-centered grid and drop at most one trailing
    # partial bin created by the chromosome boundary.
    n_bins_inbounds = (clipped_end - clipped_start) // bin_size_bp
    if n_bins_inbounds <= 0:
        raise ValueError(
            f"clipped DFT window is shorter than one bin: "
            f"{resolved_chrom}:{clipped_start}-{clipped_end}"
        )
    clipped_end = clipped_start + n_bins_inbounds * bin_size_bp

    n_bins_total = window_bp // bin_size_bp
    pad_left_bins = max(0, (0 - raw_start + bin_size_bp - 1) // bin_size_bp)
    pad_left_bins = min(pad_left_bins, n_bins_total)
    pad_right_bins = n_bins_total - n_bins_inbounds - pad_left_bins
    if pad_right_bins < 0:
        # This can only happen when ceil-left padding over-counts due to a
        # sub-bin raw_start. Preserve the fixed-N invariant by assigning the
        # remainder to in-bounds bins.
        pad_right_bins = 0
        n_bins_inbounds = n_bins_total - pad_left_bins
        clipped_end = clipped_start + n_bins_inbounds * bin_size_bp

    dist_left_bp = pos
    dist_right_bp = chrom_len - pos

    if chrom_baseline is not None and math.isfinite(chrom_baseline):
        pad_baseline = float(chrom_baseline)
        pad_strategy = "chrom_baseline"
    else:
        pad_baseline = float("nan")
        pad_strategy = "inbounds_mean"

    return SafeWindow(
        chrom=resolved_chrom,
        start=clipped_start,
        end=clipped_end,
        n_bins_total=n_bins_total,
        n_bins_inbounds=n_bins_inbounds,
        pad_left_bins=pad_left_bins,
        pad_right_bins=pad_right_bins,
        truncated_left=raw_start < 0,
        truncated_right=raw_end > chrom_len,
        coverage_frac=n_bins_inbounds / n_bins_total,
        dist_left_bp=dist_left_bp,
        dist_right_bp=dist_right_bp,
        dist_telomere_bp=min(dist_left_bp, dist_right_bp),
        pad_baseline=pad_baseline,
        pad_strategy=pad_strategy,
    )


def safe_hic_anchor(
    chrom: str,
    pos: int,
    half_bp: int,
    chrom_sizes: dict[str, int],
) -> tuple[int, int]:
    """Return a Hi-C anchor interval clipped to chromosome bounds."""
    if half_bp < 0:
        raise ValueError(f"half_bp must be non-negative, got {half_bp}")
    resolved_chrom = _resolve_chrom(chrom, chrom_sizes)
    chrom_len = int(chrom_sizes[resolved_chrom])
    start = max(0, pos - half_bp)
    end = min(chrom_len, pos + half_bp)
    if end <= start:
        raise ValueError(f"empty Hi-C anchor after clipping: {resolved_chrom}:{start}-{end}")
    return start, end
