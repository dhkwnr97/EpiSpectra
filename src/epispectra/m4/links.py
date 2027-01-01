"""The genes that each locus variant may act on: stage ``m4``.

A gene is linked to a variant by its position in a CDS exon or splice site of the gene
(``coding``), or by an enhancer-gene link of the bundle whose element the variant
overlaps (``re2g``). A variant with neither gets its nearest protein-coding genes
(``distance``).

A variant covers the BED interval ``[pos - 1, pos - 1 + len(ref))``. The distance to a
TSS is the number of bases from that interval to the TSS base, 0 when the base is in it.
"""

from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import polars as pl
from numpy.typing import NDArray

from epispectra.bundle.manifest import identity_files
from epispectra.bundle.reader import Bundle
from epispectra.config import config_hash
from epispectra.pipeline import RunContext
from epispectra.provenance import StageRecord, make_stage_record, sha256_file
from epispectra.schemas import M4_LINKS

STAGE = "m4"
SECTIONS = ("reference",)
LINKS_OUTPUT = "m4_links.parquet"
VARIANT_OUTPUT = "m4_variant.parquet"

_N_NEAREST = 3
# Positions further apart than this are read from the link table in separate windows.
_WINDOW_GAP = 1_000_000
# Variant and link pairs that are held at once; a variant's own pairs are never split.
_PAIRS_PER_CHUNK = 4_000_000
_TSS_KEY = 1 << 32  # above every position, so that gene code and position make one key
# ``link_source`` in rank order.
_CODING, _RE2G, _DISTANCE = 0, 1, 2
_SOURCES = {_CODING: "coding", _RE2G: "re2g", _DISTANCE: "distance"}

_LINKS_SCHEMA: dict[str, type[pl.DataType]] = {
    "variant_id": pl.String,
    "gene_id": pl.String,
    "gene_symbol": pl.String,
    "link_source": pl.String,
    "score": pl.Float32,
    "n_biosamples": pl.UInt32,
    "distance_to_tss": pl.Int64,
    "rank": pl.UInt32,
    "in_context": pl.Boolean,
}
# One linked gene of one variant; ``vi`` is the row of the variant in the input.
_ROW_SCHEMA: dict[str, type[pl.DataType]] = {
    "vi": pl.Int64,
    "gene_id": pl.String,
    "kind": pl.Int8,
    "score": pl.Float32,
    "n_biosamples": pl.UInt32,
    "in_context": pl.Boolean,
}
_VARIANT_COLUMNS = (
    "variant_id",
    "e2g_linked",
    "coding_splice",
    "in_cds",
    "near_splice",
    "link_fallback",
)

_Ints = NDArray[np.int64]


def _expand(low: _Ints, high: _Ints) -> tuple[_Ints, _Ints]:
    """``(owner, index)`` for every ``index`` in ``range(low[owner], high[owner])``."""
    counts = high - low
    owner = np.repeat(np.arange(low.size, dtype=np.int64), counts)
    offset = np.repeat(low - np.cumsum(counts) + counts, counts)
    return owner, np.arange(owner.size, dtype=np.int64) + offset


def _overlaps(begin: _Ints, stop: _Ints, starts: _Ints, ends: _Ints) -> tuple[_Ints, _Ints]:
    """Every pair of a variant ``[begin, stop)`` and an interval that overlap.

    ``begin`` is sorted; the intervals may be in any order and overlap each other.
    Returns the variant and the interval index of each pair. Time and memory grow with
    the number of pairs, not with the product of the two sizes.
    """
    order = np.argsort(starts, kind="stable")
    ordered = starts[order]
    # The intervals that start inside the variant ...
    inside, at = _expand(np.searchsorted(ordered, begin), np.searchsorted(ordered, stop))
    # ... and those that start before it and reach into it.
    low = np.searchsorted(begin, starts, side="right")
    interval, variant = _expand(low, np.maximum(low, np.searchsorted(begin, ends)))
    return np.concatenate([inside, variant]), np.concatenate([order[at], interval])


def _coding_rows(
    rows: _Ints, begin: _Ints, stop: _Ints, intervals: pl.DataFrame
) -> tuple[_Ints, pl.DataFrame]:
    """The variants in an interval of ``intervals``, and their (``vi``, ``gene_id``)."""
    variant, interval = _overlaps(
        begin, stop, intervals["start"].to_numpy(), intervals["end"].to_numpy()
    )
    genes = pl.DataFrame(
        {"vi": rows[variant], "gene_id": intervals["gene_id"].gather(interval)},
        schema={"vi": pl.Int64, "gene_id": pl.String},
    )
    return rows[np.unique(variant)], genes


def _windows(begin: _Ints, stop: _Ints) -> list[tuple[int, int]]:
    """Slices of the variants, sorted by ``begin``, that one link query covers."""
    cuts = (np.flatnonzero(np.diff(begin) > _WINDOW_GAP) + 1).tolist()
    return list(zip([0, *cuts], [*cuts, begin.size], strict=True))


def _chunks(counts: _Ints) -> list[tuple[int, int]]:
    """Slices of the variants with about ``_PAIRS_PER_CHUNK`` pairs each."""
    number = (np.cumsum(counts) - counts) // _PAIRS_PER_CHUNK
    cuts = (np.flatnonzero(np.diff(number)) + 1).tolist()
    return list(zip([0, *cuts], [*cuts, counts.size], strict=True))


def _window_links(
    rows: _Ints, begin: _Ints, stop: _Ints, links: pl.DataFrame, members: pl.Series | None
) -> list[pl.DataFrame]:
    """The ``re2g`` rows of the variants of one window.

    ``members`` are the ``biosample_idx`` of the groups, None for all biosamples.
    """
    if links.is_empty():
        return []
    # Integer gene codes, in ``gene_id`` order, keep the pair tables small.
    names = links["gene_id"].unique().sort()
    starts, ends = links["start"].to_numpy(), links["end"].to_numpy()
    table = links.select(
        pl.col("gene_id").cast(pl.Enum(names)).to_physical().alias("gene"),
        "biosample_idx",
        "score",
        (
            pl.lit(True) if members is None else pl.col("biosample_idx").is_in(members.implode())
        ).alias("in_context"),
    )
    counts = np.searchsorted(np.sort(starts), stop) - np.searchsorted(
        np.sort(ends), begin, side="right"
    )
    found: list[pl.DataFrame] = []
    for first, last in _chunks(counts):
        if not counts[first:last].any():
            continue
        near = np.flatnonzero((starts < stop[first:last].max()) & (ends > begin[first]))
        variant, link = _overlaps(begin[first:last], stop[first:last], starts[near], ends[near])
        genes = (
            table[near[link]]
            .with_columns(pl.Series("vi", rows[first:last][variant]))
            .group_by("vi", "gene", "in_context")
            .agg(
                pl.col("score").max(),
                pl.col("biosample_idx").n_unique().alias("n_biosamples"),
            )
            # Links of other groups count only for a variant without one in the groups.
            .filter(pl.col("in_context") == pl.col("in_context").max().over("vi"))
        )
        found.append(
            genes.select(
                "vi",
                names.gather(genes["gene"]).alias("gene_id"),
                pl.lit(_RE2G, dtype=pl.Int8).alias("kind"),
                "score",
                pl.col("n_biosamples").cast(pl.UInt32),
                "in_context",
            )
        )
    return found


def _first_genes(positions: list[int], genes: list[int]) -> tuple[_Ints, _Ints]:
    """The first ``_N_NEAREST`` different genes from each index of a TSS list onwards.

    Returns their codes and positions, of shape (``len(positions) + 1``,
    ``_N_NEAREST``); the code is -1 where there is no further gene.
    """
    codes = np.full((len(genes) + 1, _N_NEAREST), -1, dtype=np.int64)
    places = np.zeros_like(codes)
    ahead: list[tuple[int, int]] = []
    for i in range(len(genes) - 1, -1, -1):
        rest = [pair for pair in ahead if pair[0] != genes[i]]
        ahead = [(genes[i], positions[i]), *rest][:_N_NEAREST]
        for column, (gene, position) in enumerate(ahead):
            codes[i, column] = gene
            places[i, column] = position
    return codes, places


def _nearest_genes(
    rows: _Ints, begin: _Ints, stop: _Ints, tss: pl.DataFrame
) -> pl.DataFrame | None:
    """The ``distance`` rows of the variants, from the TSS of one chromosome.

    ``tss`` holds ``gene_id`` and the 0-based ``base`` of protein-coding genes. A gene
    counts with its nearest TSS; of equal distances the smaller ``gene_id`` wins.
    """
    if tss.is_empty() or rows.size == 0:
        return None
    names = tss["gene_id"].unique().sort()
    coded = tss.select(pl.col("gene_id").cast(pl.Enum(names)).to_physical().alias("gene"), "base")
    up = coded.sort("base", "gene")
    position, gene = up["base"].to_numpy(), up["gene"].to_numpy().astype(np.int64)
    # The TSS inside the variant: all of them are at distance 0.
    low, high = np.searchsorted(position, begin), np.searchsorted(position, stop)
    variant, at = _expand(low, high)
    variants = [variant]
    genes = [gene[at]]
    distances = [np.zeros(at.size, dtype=np.int64)]
    # After the variant, then before it: a walk over falling positions.
    codes, places = _first_genes(position.tolist(), gene.tolist())
    every = np.repeat(np.arange(rows.size, dtype=np.int64), _N_NEAREST)
    variants.append(every)
    genes.append(codes[high].ravel())
    distances.append((places[high] - stop[:, None] + 1).ravel())
    down = coded.sort("base", "gene", descending=[True, False])
    codes, places = _first_genes(down["base"].to_list(), down["gene"].cast(pl.Int64).to_list())
    first_before = position.size - low  # in ``down``
    variants.append(every)
    genes.append(codes[first_before].ravel())
    distances.append((begin[:, None] - places[first_before]).ravel())

    nearest = (
        pl.DataFrame(
            {
                "variant": np.concatenate(variants),
                "gene": np.concatenate(genes),
                "distance": np.concatenate(distances),
            }
        )
        .filter(pl.col("gene") >= 0)
        .group_by("variant", "gene")
        .agg(pl.col("distance").min())
        .sort("variant", "distance", "gene")
        .group_by("variant", maintain_order=True)
        .head(_N_NEAREST)
    )
    return pl.DataFrame(
        {
            "vi": rows[nearest["variant"].to_numpy()],
            "gene_id": names.gather(nearest["gene"]),
        }
    ).select(
        "vi",
        "gene_id",
        pl.lit(_DISTANCE, dtype=pl.Int8).alias("kind"),
        pl.lit(None, dtype=pl.Float32).alias("score"),
        pl.lit(None, dtype=pl.UInt32).alias("n_biosamples"),
        pl.lit(None, dtype=pl.Boolean).alias("in_context"),
    )


def _tss_distance(linked: pl.DataFrame, begin: _Ints, stop: _Ints, tss: pl.DataFrame) -> pl.Series:
    """``distance_to_tss`` of each (``vi``, ``gene_id``) row; null for a gene without a TSS.

    ``begin`` and ``stop`` are indexed by ``vi``.
    """
    names = tss["gene_id"].unique().sort()
    gene_type = pl.Enum(names)
    keys = np.sort(
        tss.select(
            pl.col("gene_id").cast(gene_type).to_physical().cast(pl.Int64) * _TSS_KEY
            + pl.col("base")
        )
        .to_series()
        .to_numpy()
    )
    code = (
        linked["gene_id"]
        .cast(gene_type, strict=False)
        .to_physical()
        .cast(pl.Int64)
        .fill_null(-1)
        .to_numpy()
    )
    vi = linked["vi"].to_numpy()
    first, last = begin[vi], stop[vi] - 1
    distance = np.full(code.size, np.iinfo(np.int64).max)
    if keys.size:
        after = np.searchsorted(keys, code * _TSS_KEY + first)
        # The first TSS from ``first`` on, and the one before it.
        for index in (after, after - 1):
            key = keys[np.clip(index, 0, keys.size - 1)]
            base = key % _TSS_KEY
            gap = np.maximum(np.maximum(first - base, base - last), 0)
            distance = np.where(key // _TSS_KEY == code, np.minimum(distance, gap), distance)
    found = pl.Series("distance_to_tss", distance, dtype=pl.Int64)
    return found.replace(np.iinfo(np.int64).max, None)


def _members(bundle: Bundle, groups: Sequence[str]) -> pl.Series | None:
    """The ``biosample_idx`` of the groups; None if every biosample is in them."""
    names = bundle.resolve_groups(groups)
    if "all" in names:
        return None
    return bundle.biosamples().filter(pl.col("group").is_in(names))["biosample_idx"]


def annotate_links(
    variants: pl.DataFrame, bundle: Bundle, groups: Sequence[str]
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """The ``m4_links`` and ``m4_variant`` tables.

    ``variants`` needs ``variant_id``, ``chrom``, ``pos`` and ``ref``. ``m4_variant``
    has one row per variant in the order of ``variants``; ``m4_links`` is in that
    order too, then by ``rank``. An unknown group is a ``BundleError``.
    """
    members = _members(bundle, groups)
    genes = bundle.genes()
    # 0-based from here on.
    tss = bundle.tss().with_columns(base=pl.col("pos") - 1)
    coding_tss = tss.join(
        genes.filter(gene_type="protein_coding").select("gene_id"), on="gene_id", how="semi"
    )
    cds = bundle.exons().filter("is_cds")
    splice = bundle.splice_sites()

    n = variants.height
    chroms = variants["chrom"].to_numpy()
    all_begin = variants["pos"].to_numpy().astype(np.int64) - 1
    all_stop = all_begin + variants["ref"].str.len_chars().to_numpy().astype(np.int64)
    in_cds = np.zeros(n, dtype=np.bool_)
    near_splice = np.zeros(n, dtype=np.bool_)
    e2g_linked = np.zeros(n, dtype=np.uint8)
    link_fallback = np.ones(n, dtype=np.bool_)
    parts = [pl.DataFrame(schema=_ROW_SCHEMA | {"distance_to_tss": pl.Int64})]

    for chrom in variants["chrom"].unique().sort().to_list():
        rows = np.flatnonzero(chroms == chrom)
        rows = rows[np.argsort(all_begin[rows], kind="stable")]
        begin, stop = all_begin[rows], all_stop[rows]
        found = [pl.DataFrame(schema=_ROW_SCHEMA)]

        coding: list[pl.DataFrame] = []
        for flag, table in ((in_cds, cds), (near_splice, splice)):
            hit, pairs = _coding_rows(rows, begin, stop, table.filter(chrom=chrom))
            flag[hit] = True
            coding.append(pairs)
        found.append(
            pl.concat(coding)
            .unique()
            .select(
                "vi",
                "gene_id",
                pl.lit(_CODING, dtype=pl.Int8).alias("kind"),
                pl.lit(None, dtype=pl.Float32).alias("score"),
                pl.lit(None, dtype=pl.UInt32).alias("n_biosamples"),
                pl.lit(None, dtype=pl.Boolean).alias("in_context"),
            )
        )

        for first, last in _windows(begin, stop):
            links = bundle.e2g(chrom, int(begin[first]), int(stop[first:last].max()))
            found += _window_links(
                rows[first:last], begin[first:last], stop[first:last], links, members
            )

        linked = pl.concat(found)
        link_fallback[linked["vi"].to_numpy()] = False
        e2g_linked[linked.filter("in_context")["vi"].to_numpy()] = 1
        alone = link_fallback[rows]
        nearest = _nearest_genes(
            rows[alone], begin[alone], stop[alone], coding_tss.filter(chrom=chrom)
        )
        if nearest is not None:
            linked = pl.concat([linked, nearest])
        distance = _tss_distance(linked, all_begin, all_stop, tss.filter(chrom=chrom))
        parts.append(linked.with_columns(distance))

    ids = variants["variant_id"]
    ordered = (
        pl.concat(parts)
        .with_columns(
            # Within a kind: falling score for re2g, rising distance for distance.
            order=pl.when(pl.col("kind") == _RE2G)
            .then(-pl.col("score").cast(pl.Float64))
            .when(pl.col("kind") == _DISTANCE)
            .then(pl.col("distance_to_tss").cast(pl.Float64))
            .otherwise(0.0)
        )
        .sort("vi", "kind", "order", "gene_id")
    )
    links = (
        ordered.join(
            genes.select("gene_id", "gene_symbol"),
            on="gene_id",
            how="left",
            maintain_order="left",
        )
        .with_columns(
            ids.gather(ordered["vi"]).alias("variant_id"),
            pl.col("kind").replace_strict(_SOURCES, return_dtype=pl.String).alias("link_source"),
            (pl.int_range(pl.len()).over("vi") + 1).cast(pl.UInt32).alias("rank"),
        )
        .select(pl.col(name).cast(dtype) for name, dtype in _LINKS_SCHEMA.items())
    )
    per_variant = pl.DataFrame(
        {
            "variant_id": ids,
            "e2g_linked": e2g_linked,
            "coding_splice": (in_cds | near_splice).astype(np.uint8),
            "in_cds": in_cds,
            "near_splice": near_splice,
            "link_fallback": link_fallback,
        }
    )
    return links, per_variant


def inputs(ctx: RunContext) -> dict[str, Path]:
    """The files that the stage reads."""
    return {
        "m1_bf": ctx.path("m1_bf.parquet"),
        "m0_variants": ctx.path("m0_variants.parquet"),
        "m3_groups": ctx.path("m3_groups.json"),
        **identity_files(ctx.cfg.reference.bundle),
    }


def run(ctx: RunContext) -> StageRecord:
    """Write the two ``m4`` tables and return the record, which the caller writes."""
    started = datetime.now(UTC)
    bundle = Bundle(ctx.cfg.reference.bundle)
    input_hashes = {name: sha256_file(path) for name, path in inputs(ctx).items()}
    bf = ctx.read("m1_bf.parquet", ("variant_id", "chrom", "pos"))
    alleles = ctx.read("m0_variants.parquet", ("variant_id", "ref"))
    bf = bf.join(
        alleles.select("variant_id", "ref"), on="variant_id", how="left", maintain_order="left"
    )
    missing = bf["ref"].null_count()
    if missing:
        raise ValueError(f"m0_variants.parquet lacks {missing} variants of m1_bf.parquet")

    groups: list[str] = ctx.read_json("m3_groups.json")["groups"]
    links, variants = annotate_links(bf, bundle, groups)
    ctx.write(LINKS_OUTPUT, links, M4_LINKS)
    ctx.write(VARIANT_OUTPUT, variants, _VARIANT_COLUMNS)
    return make_stage_record(
        STAGE,
        ctx.run_dir,
        input_hashes=input_hashes,
        config_hash=config_hash(ctx.cfg, SECTIONS),
        outputs=[LINKS_OUTPUT, VARIANT_OUTPUT],
        rows={LINKS_OUTPUT: links.height, VARIANT_OUTPUT: variants.height},
        warnings=[],
        started=started,
    )
