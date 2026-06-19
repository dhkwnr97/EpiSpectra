"""ENCODE accession-folder validator + BigWig binning reader.

EpiSpectra never auto-downloads ENCODE files. The user places each accession
under `epispectra_data/raw/epigenome/encode/<ENCSR...>/` with its `metadata.json`
and signal files. Functions here validate layout and read BigWig signal into
1 kb-binned numpy vectors for the DFT lens (M2).

Per `docs/v2_03 §3.1`:
- DFT lens: ATAC-seq BigWig (1 kb bins over 1 Mb window)
- Wavelet lens: H3K9ac / H3K27ac peaks (BED)
- Variant-element overlap: cCRE BED file
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pyBigWig  # type: ignore[import-untyped]

from epispectra.util.logging import get_logger

_LOG = get_logger(__name__)

Float32Array = npt.NDArray[np.float32]


@dataclass(frozen=True)
class EncodeValidation:
    """Structured outcome of an ENCODE accession folder check."""

    accession: str
    has_metadata_json: bool
    has_bigwig: bool
    has_narrowpeak: bool
    genome_build: str | None
    issues: tuple[str, ...]

    @property
    def ok(self) -> bool:
        """`True` if no blocking issues. Missing BED is non-blocking; missing
        BigWig is blocking only for the DFT lens."""
        return len(self.issues) == 0


def validate_encode_accession_dir(accession_dir: Path) -> EncodeValidation:
    """Audit a user-placed ENCODE accession folder.

    Parameters
    ----------
    accession_dir:
        e.g. `epispectra_data/raw/epigenome/encode/ENCSR000ABC/`.

    Returns
    -------
    EncodeValidation
        Structured report. Populates `issues` for: missing folder, missing
        metadata.json, non-GRCh38 genome build, and missing both BigWig + BED.
    """
    accession = accession_dir.name
    issues: list[str] = []

    if not accession_dir.exists():
        return EncodeValidation(
            accession=accession,
            has_metadata_json=False,
            has_bigwig=False,
            has_narrowpeak=False,
            genome_build=None,
            issues=(f"accession folder does not exist: {accession_dir}",),
        )

    metadata_path = accession_dir / "metadata.json"
    has_metadata = metadata_path.exists()
    genome_build: str | None = None
    if has_metadata:
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            genome_build = metadata.get("assembly") or metadata.get("genome_build")
            if genome_build and genome_build not in ("GRCh38", "hg38"):
                issues.append(
                    f"genome build is {genome_build!r}; expected GRCh38/hg38. "
                    "Lift over via data/liftover.py before use."
                )
        except json.JSONDecodeError as exc:
            issues.append(f"metadata.json present but malformed: {exc}")
    else:
        issues.append("metadata.json missing — provenance cannot be tracked")

    bigwigs = list(accession_dir.glob("*.bigWig")) + list(accession_dir.glob("*.bw"))
    narrowpeaks = list(accession_dir.glob("*.bed.gz")) + list(accession_dir.glob("*.bed"))
    has_bigwig = len(bigwigs) > 0
    has_narrowpeak = len(narrowpeaks) > 0

    if not has_bigwig and not has_narrowpeak:
        issues.append("no BigWig or BED file found in accession folder")

    return EncodeValidation(
        accession=accession,
        has_metadata_json=has_metadata,
        has_bigwig=has_bigwig,
        has_narrowpeak=has_narrowpeak,
        genome_build=genome_build,
        issues=tuple(issues),
    )


def bigwig_to_binned_signal(
    bigwig_path: Path,
    chrom: str,
    start: int,
    end: int,
    bin_size_bp: int = 1000,
    fill_missing: float = 0.0,
    pad_to_bins: int | None = None,
    pad_left_bins: int = 0,
    pad_right_bins: int | None = None,
    pad_value: float | str = "inbounds_mean",
) -> Float32Array:
    """Read a BigWig and return a binned mean-signal vector.

    Parameters
    ----------
    bigwig_path:
        Path to a `.bigWig` or `.bw` file.
    chrom:
        Chromosome name in the BigWig's native convention (e.g. `"chr1"` for
        UCSC, `"1"` for Ensembl). The function auto-detects and adjusts.
    start, end:
        0-based half-open interval `[start, end)`. Must satisfy
        `(end - start) % bin_size_bp == 0`.
    bin_size_bp:
        Bin width in bp. Default `1000` matches AlphaGenome resolution
        (`docs/v2_04 §2`).
    fill_missing:
        Value substituted for BigWig regions with no coverage data.
        Default `0.0` (consistent with the DFT preprocessing convention).
    pad_to_bins:
        Optional final vector length. When set, the in-bounds BigWig signal is
        padded on the left/right to this fixed bin count. This is intended for
        chromosome-end DFT windows where the biological locus should be kept
        but the out-of-chromosome region must not be queried from BigWig.
    pad_left_bins, pad_right_bins:
        Number of bins to pad on each side when ``pad_to_bins`` is set.
        If ``pad_right_bins`` is ``None``, it is inferred as the remaining bins.
    pad_value:
        Padding value. ``"inbounds_mean"`` pads with the observed mean so the
        synthetic out-of-chromosome region matches the local baseline before
        the DFT boundary mask is applied.

    Returns
    -------
    np.ndarray
        Shape `((end - start) // bin_size_bp,)` unless ``pad_to_bins`` is set;
        then shape ``(pad_to_bins,)``. Dtype is `float32`. Element `i` in the
        unpadded part is the **mean** of the BigWig signal over
        `[start + i*bin_size_bp, start + (i+1)*bin_size_bp)`.

    Raises
    ------
    ValueError
        If `(end - start) % bin_size_bp != 0`, if `end <= start`, or if the
        chromosome is not present in the BigWig.
    """
    if end <= start:
        raise ValueError(f"end ({end}) must be > start ({start})")
    span = end - start
    if span % bin_size_bp != 0:
        raise ValueError(
            f"span {span} is not divisible by bin_size_bp {bin_size_bp}"
        )
    n_bins = span // bin_size_bp
    if pad_to_bins is not None:
        if pad_to_bins <= 0:
            raise ValueError(f"pad_to_bins must be positive, got {pad_to_bins}")
        if pad_left_bins < 0:
            raise ValueError(f"pad_left_bins must be non-negative, got {pad_left_bins}")
        if pad_right_bins is None:
            pad_right_bins = pad_to_bins - n_bins - pad_left_bins
        if pad_right_bins < 0:
            raise ValueError(f"pad_right_bins must be non-negative, got {pad_right_bins}")
        if pad_left_bins + n_bins + pad_right_bins != pad_to_bins:
            raise ValueError(
                "pad_left_bins + inbounds bins + pad_right_bins must equal "
                f"pad_to_bins ({pad_left_bins} + {n_bins} + {pad_right_bins} != {pad_to_bins})"
            )

    bw = pyBigWig.open(str(bigwig_path))
    try:
        chroms = bw.chroms()
        if chrom not in chroms:
            alt = chrom.removeprefix("chr") if chrom.startswith("chr") else f"chr{chrom}"
            if alt in chroms:
                chrom = alt
            else:
                raise ValueError(
                    f"chromosome {chrom!r} not in BigWig (available: "
                    f"{sorted(chroms)[:10]}{'…' if len(chroms) > 10 else ''})"
                )

        chrom_len = int(chroms[chrom])
        if end > chrom_len:
            raise ValueError(
                f"end {end} exceeds chromosome length {chrom_len} on {chrom}"
            )

        values = bw.stats(chrom, start, end, type="mean", nBins=n_bins)
    finally:
        bw.close()

    arr = np.fromiter(
        (fill_missing if v is None else float(v) for v in values),
        dtype=np.float32,
        count=n_bins,
    )
    if pad_to_bins is not None:
        if pad_value == "inbounds_mean":
            fill = float(arr.mean()) if arr.size > 0 else float(fill_missing)
        elif isinstance(pad_value, int | float):
            fill = float(pad_value)
        else:
            raise ValueError(
                "pad_value must be 'inbounds_mean' or a numeric value, "
                f"got {pad_value!r}"
            )
        arr = np.pad(
            arr,
            (pad_left_bins, int(pad_right_bins)),
            mode="constant",
            constant_values=fill,
        ).astype(np.float32, copy=False)
    _LOG.debug(
        "BigWig %s %s:%d-%d → %d bins (mean=%.4f, n_missing=%d)",
        bigwig_path.name, chrom, start, end, arr.size, float(arr.mean()),
        int(np.sum(np.fromiter((v is None for v in values), dtype=bool, count=n_bins))),
    )
    return arr
