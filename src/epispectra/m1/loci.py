"""Define GWAS loci from the harmonized variant table and assign variants to them.

A locus interval is BED (0-based, half-open), so it holds the variants with
``start < pos <= end``. The kept loci of one chromosome do not overlap.
"""

from bisect import bisect_left, insort
from itertools import pairwise

import polars as pl
from scipy.stats import norm

from epispectra.config import LociConfig, parse_region

_SCHEMA: dict[str, type[pl.DataType]] = {
    "locus_id": pl.String,
    "chrom": pl.String,
    "start": pl.Int64,
    "end": pl.Int64,
    "lead_variant": pl.String,
    "lead_pos": pl.Int64,
    "lead_z": pl.Float64,
    "status": pl.String,
    "rank": pl.Int64,
}
LOCI_COLUMNS: tuple[str, ...] = tuple(_SCHEMA)

_NAMED_CHROMS = {"X": 23, "Y": 24, "M": 25}


def _chrom_number() -> pl.Expr:
    """The chromosome number of ``chrom``, by which ties are ordered."""
    name = pl.col("chrom").str.strip_prefix("chr")
    return pl.coalesce(
        name.cast(pl.Int64, strict=False),
        name.replace_strict(_NAMED_CHROMS, default=None, return_dtype=pl.Int64),
    )


def _by_strength(variants: pl.DataFrame) -> pl.DataFrame:
    """Largest |z| first; ties by chromosome number, position, REF and ALT."""
    return variants.sort(
        pl.col("z").abs(),
        _chrom_number(),
        "pos",
        "ref",
        "alt",
        descending=[True, False, False, False, False],
    )


def z_threshold(p: float) -> float:
    """The |z| of a two-sided p value."""
    return float(norm.isf(p / 2))


def _leads(variants: pl.DataFrame, cfg: LociConfig) -> pl.DataFrame:
    """The lead variants of the significant variants, strongest first."""
    significant = _by_strength(variants.filter(pl.col("z").abs() > z_threshold(cfg.p_threshold)))
    window = cfg.window_kb * 1000
    positions: dict[str, list[int]] = {}  # sorted lead positions of each chromosome
    rows: list[int] = []
    for row, (chrom, pos) in enumerate(significant.select("chrom", "pos").iter_rows()):
        taken = positions.setdefault(chrom, [])
        i = bisect_left(taken, pos - window)
        if i < len(taken) and taken[i] <= pos + window:
            continue  # absorbed by a stronger lead
        insort(taken, pos)
        rows.append(row)
    return significant[rows]


def _intervals(leads: pl.DataFrame, window: int) -> tuple[list[int], list[int]]:
    """``start`` and ``end`` of each lead's window, cut at the midpoint where two overlap."""
    chroms: list[str] = leads["chrom"].to_list()
    positions: list[int] = leads["pos"].to_list()
    starts = [max(0, pos - 1 - window) for pos in positions]
    ends = [pos + window for pos in positions]
    order = sorted(range(leads.height), key=lambda i: (chroms[i], positions[i]))
    for left, right in pairwise(order):
        if chroms[left] == chroms[right] and ends[left] > starts[right]:
            ends[left] = starts[right] = (positions[left] + positions[right]) // 2
    return starts, ends


def _table(
    leads: pl.DataFrame, starts: list[int], ends: list[int], status: list[str]
) -> pl.DataFrame:
    """The loci table of leads that are already in rank order."""
    chroms = leads["chrom"].to_list()
    positions = leads["pos"].to_list()
    return pl.DataFrame(
        {
            "locus_id": [f"{c}_{p}" for c, p in zip(chroms, positions, strict=True)],
            "chrom": chroms,
            "start": starts,
            "end": ends,
            "lead_variant": leads["variant_id"],
            "lead_pos": positions,
            "lead_z": leads["z"],
            "status": status,
            "rank": range(1, leads.height + 1),
        },
        schema=_SCHEMA,
    )


def _restricted(variants: pl.DataFrame, regions: list[str]) -> pl.DataFrame:
    """One kept locus per region, led by its largest |z|, whatever its p value."""
    found: list[pl.DataFrame] = []
    for text in regions:
        chrom, start, end = parse_region(text)
        inside = variants.filter(
            (pl.col("chrom") == chrom) & (pl.col("pos") > start) & (pl.col("pos") <= end)
        )
        if inside.is_empty():
            raise ValueError(f"restrict_to region {text!r} holds no variant")
        lead = _by_strength(inside).head(1)
        found.append(lead.with_columns(start=pl.lit(start), end=pl.lit(end)))
    if not found:
        return pl.DataFrame(schema=_SCHEMA)
    leads = _by_strength(pl.concat(found))
    return _table(leads, leads["start"].to_list(), leads["end"].to_list(), ["kept"] * leads.height)


def define_loci(variants: pl.DataFrame, cfg: LociConfig) -> pl.DataFrame:
    """One row per locus, in rank order: by the |z| of the lead variant.

    With ``restrict_to``, each region is a locus. Otherwise every significant variant
    is absorbed by the strongest lead within ``window_kb``; then a locus whose lead
    lies in an excluded region gets the status ``excluded_region``, and of the others
    those beyond the first ``max_loci`` get ``over_max``.
    """
    if cfg.restrict_to is not None:
        return _restricted(variants, cfg.restrict_to)
    leads = _leads(variants, cfg)
    starts, ends = _intervals(leads, cfg.window_kb * 1000)
    excluded = [parse_region(text) for text in cfg.exclude_regions]
    status: list[str] = []
    kept = 0
    for chrom, pos in leads.select("chrom", "pos").iter_rows():
        if any(chrom == name and start < pos <= end for name, start, end in excluded):
            status.append("excluded_region")
        elif kept < cfg.max_loci:
            status.append("kept")
            kept += 1
        else:
            status.append("over_max")
    return _table(leads, starts, ends, status)


def assign_variants(variants: pl.DataFrame, loci: pl.DataFrame) -> pl.DataFrame:
    """The variants inside kept loci with their ``locus_id``.

    Rows are ordered by locus rank, then position, REF and ALT.
    """
    by_chrom = variants.sort("pos", "ref", "alt").partition_by("chrom", as_dict=True)
    kept = loci.filter(pl.col("status") == "kept").sort("rank")
    parts = [variants.clear().with_columns(locus_id=pl.lit("", dtype=pl.String))]
    for locus_id, chrom, start, end in kept.select("locus_id", "chrom", "start", "end").iter_rows():
        table = by_chrom.get((chrom,))
        if table is None:
            continue
        low = table["pos"].search_sorted(start, side="right")
        high = table["pos"].search_sorted(end, side="right")
        parts.append(table.slice(low, high - low).with_columns(locus_id=pl.lit(locus_id)))
    return pl.concat(parts)
