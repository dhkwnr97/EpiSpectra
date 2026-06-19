r"""gnomAD MAF lookup parser.

The user places gnomAD sites VCFs manually under
`epispectra_data/raw/variant/gnomad/v<X>/`. We stream the VCF and return
allele-frequency rows joinable on `variant_id` (`docs/v2_03 §11.1`).
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import polars as pl
import pysam

from epispectra.util.logging import get_logger

_LOG = get_logger(__name__)


def _ensure_chr_prefix(chrom: str) -> str:
    return chrom if chrom.startswith("chr") else f"chr{chrom}"


def load_gnomad_maf(
    sites_vcf: Path,
    variant_ids: Iterable[str] | None = None,
    af_info_field: str = "AF",
    popmax_info_field: str | None = "AF_popmax",
) -> pl.DataFrame:
    r"""Stream a gnomAD sites VCF and emit one row per (variant_id, AF, AF_popmax).

    Parameters
    ----------
    sites_vcf:
        Path to a bgzipped gnomAD sites VCF (must have `.tbi`).
    variant_ids:
        Optional iterable of canonical `chr{N}_{pos}_{ref}_{alt}` ids to
        restrict the scan to. When provided, we use the index to `fetch` each
        position individually — much faster than streaming the full file.
        When `None`, the entire VCF is streamed.
    af_info_field:
        INFO field name for global AF. Default `"AF"` (gnomAD v4 convention).
    popmax_info_field:
        Optional INFO field for population-max AF; set to `None` to skip.

    Returns
    -------
    pl.DataFrame
        Columns: `variant_id`, `gnomad_maf` (float64), `gnomad_popmax` (float64
        or null if `popmax_info_field` is None).

    Notes
    -----
    `gnomad_maf` is the minor-allele frequency, i.e. `min(AF, 1 - AF)`. We do
    NOT use `AF_popmax` for `gnomad_maf` because that destabilizes the column
    semantics when ancestry filtering varies across studies. `gnomad_popmax` is
    kept as a separate column for downstream features.
    """
    if not sites_vcf.exists():
        raise FileNotFoundError(f"gnomAD sites VCF not found: {sites_vcf}")

    _LOG.info("Loading gnomAD AF from %s (variant_ids=%s)",
              sites_vcf, "subset" if variant_ids is not None else "full scan")

    wanted: dict[tuple[str, int, str, str], str] | None = None
    if variant_ids is not None:
        wanted = {}
        for vid in variant_ids:
            chrom, pos_s, ref, alt = vid.split("_")
            wanted[(_ensure_chr_prefix(chrom), int(pos_s), ref.upper(), alt.upper())] = vid

    rows: list[dict[str, object]] = []
    variant_file = getattr(pysam, "VariantFile")
    with variant_file(str(sites_vcf)) as vcf:
        iterator = (
            _fetch_targeted(vcf, wanted) if wanted is not None else vcf
        )
        for rec in iterator:
            ref = rec.ref
            alts = rec.alts
            if ref is None or alts is None:
                continue
            chrom = _ensure_chr_prefix(str(rec.chrom))
            ref_upper = str(ref).upper()
            for alt in alts:
                if alt is None:
                    continue
                alt_upper = str(alt).upper()
                if len(ref_upper) != 1 or len(alt_upper) != 1:
                    continue
                vid = f"{chrom}_{rec.pos}_{ref_upper}_{alt_upper}"
                if wanted is not None and vid not in wanted.values():
                    continue

                af_raw = rec.info.get(af_info_field)
                af = _coerce_first_float(af_raw)
                if af is None:
                    continue

                maf = min(af, 1.0 - af)

                popmax: float | None = None
                if popmax_info_field is not None:
                    popmax = _coerce_first_float(rec.info.get(popmax_info_field))

                rows.append({
                    "variant_id": vid,
                    "gnomad_maf": maf,
                    "gnomad_popmax": popmax,
                })

    _LOG.info("gnomAD: %d variant rows emitted", len(rows))
    return pl.DataFrame(
        rows,
        schema={
            "variant_id": pl.String,
            "gnomad_maf": pl.Float64,
            "gnomad_popmax": pl.Float64,
        },
    )


def _fetch_targeted(
    vcf: Any,
    wanted: dict[tuple[str, int, str, str], str],
) -> Iterator[Any]:
    r"""Iterate over only the wanted positions using `vcf.fetch`."""
    for chrom, pos, _ref, _alt in wanted:
        # gnomAD VCFs may use either "chr1" or "1"; try both.
        for query_chrom in (chrom, chrom.removeprefix("chr")):
            try:
                yield from vcf.fetch(query_chrom, pos - 1, pos)
                break
            except (ValueError, KeyError):
                continue


def _coerce_first_float(value: object) -> float | None:
    r"""gnomAD AF fields are sometimes `tuple[float]`, sometimes `float`."""
    if value is None:
        return None
    if isinstance(value, (tuple, list)):
        return float(value[0]) if value else None
    return float(value)  # type: ignore[arg-type]
