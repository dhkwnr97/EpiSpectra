"""Hi-C .mcool reader → E-P contact-edges parquet (`docs/v2_03 §11.1`).

Per blueprint:
- 4DN Hi-C / Micro-C `.mcool` at 5 kb or 10 kb resolution.
- KR balancing applied (cooler's `balance=True`).
- Edges thresholded by KR-normalized contact weight.

The user places the file under `epispectra_data/raw/contact/4dn/<accession>/`;
we load it via `cooler` and emit the canonical `contact_edges` schema:
`tissue`, `node_a`, `node_b`, `weight`, `resolution_bp`.
"""

from __future__ import annotations

from pathlib import Path
from typing import cast

import cooler  # type: ignore[import-untyped]
import pandas as pd
import polars as pl

from epispectra.util.logging import get_logger

_LOG = get_logger(__name__)


def _open_mcool(mcool_path: Path, resolution_bp: int) -> cooler.Cooler:
    """Open a `.mcool` at the requested resolution.

    `.mcool` files store multiple resolutions; the URI is
    `<path>::resolutions/<bp>`. Plain `.cool` files are opened directly.
    """
    if mcool_path.suffix == ".mcool":
        uri = f"{mcool_path}::resolutions/{resolution_bp}"
    else:
        uri = str(mcool_path)
    return cooler.Cooler(uri)


def load_mcool_to_edges(
    mcool_path: Path,
    tissue: str,
    resolution_bp: int = 10_000,
    chrom_whitelist: tuple[str, ...] | None = None,
    weight_threshold: float = 0.0,
    balance: bool = True,
    max_pixels: int | None = None,
    max_pixels_per_chunk: int | None = 1_500_000,
    cis_only: bool = True,
    anchor_regions: tuple[tuple[str, int, int], ...] | None = None,
    max_distance_bp: int | None = None,
    top_k_per_node: int | None = None,
) -> pl.DataFrame:
    """Stream a Hi-C `.mcool` and emit the canonical `contact_edges` rows.

    Parameters
    ----------
    mcool_path:
        Path to a `.mcool` or `.cool` placed manually by the user.
    tissue:
        Tissue label written into every row's `tissue` column.
    resolution_bp:
        Bin width. Default `10_000` (10 kb) per `docs/implementation_roadmap §2.4 D1.4`.
    chrom_whitelist:
        Optional tuple of chromosomes to include (e.g. `("chr1", "chr8", "chr22")`).
        `None` = all chromosomes in the cooler.
    weight_threshold:
        Drop edges with `weight <= weight_threshold`. Default `0.0` keeps everything
        that survives KR balancing (NaN bins are excluded regardless).
    balance:
        Apply KR balancing weights when reading pixels. Default `True`.
    max_pixels:
        Global safety cap on total emitted pixels.  **Default `None`** —
        no global truncation, biology-preserving.  When set, applies a
        post-concat ``nlargest(max_pixels, "weight")`` which **introduces
        chromosome-size bias** (long chromosomes have more ICE-balanced
        pixels, so they dominate the top-N ranking).  Only enable when
        the per-chunk cap and other filters are insufficient.
    max_pixels_per_chunk:
        Per-chromosome (or per-region) safety cap.  Default 1.5 M.  This
        cap is chromosome-balanced — each chrom gets the same budget — so
        it does **not** introduce chrom-size bias.  Combined with the
        ICE-balanced fetch this keeps peak RAM bounded.
    cis_only:
        If True (default), fetch intra-chromosomal contacts only (one fetch
        per chromosome). E-P regulation is overwhelmingly cis (4DN data-analysis
        pipeline, blueprint v2_03 §11.1); skipping trans contacts dramatically
        reduces RAM (avoids the :math:`K^2` chrom-pair fetch for K
        chromosomes) and removes balancing artefacts that dominate trans
        signal in ICE/KR-normalised matrices.
    anchor_regions:
        Opt-in sparsifier (default `None` = whole-chrom fetch).  Tuple of
        ``(chrom, start, end)`` triples — typically merged ±W windows
        around variant positions.  When set, replaces the whole-chrom
        fetch loop with region-restricted fetches via cooler's native
        region API.  **Biology trade-off**: drops contacts in intergenic
        deserts far from any variant.  Use only when Stage A (whole-chrom)
        exceeds desktop RAM or runtime budget.
    max_distance_bp:
        Opt-in sparsifier (default `None` = no distance filter).  Drops
        edges with :math:`|\\text{start}_2 - \\text{start}_1| > \\text{max\\_distance\\_bp}`.
        Standard E-P literature (EpiMap, ENCODE-rE2G) shows mean E-G
        distance <200 kb; setting this to 2 Mb drops <1% of canonical
        E-P loops.  Applied per chunk for memory safety.
    top_k_per_node:
        Opt-in sparsifier (default `None` = keep all edges).  Keeps an
        edge if either endpoint ranks it in its top-k strongest contacts.
        **Largest biology risk** of the three opt-ins — may drop
        sub-threshold real loops.  Requires explicit A/B validation
        against the no-top-k baseline before adoption.

    Returns
    -------
    pl.DataFrame
        Columns: `tissue` (str), `node_a` (str), `node_b` (str), `weight` (float32),
        `resolution_bp` (int32). Node IDs follow the `{chrom}:{start_bp}` format
        for stable, human-readable cross-table joins. Self-loops are dropped.

    Notes
    -----
    `weight` is the KR-balanced contact frequency (dimensionless). The exact
    semantics depend on the cooler producer; for 4DN .mcool files this matches
    the standard ICE/KR convention.

    For graph-Laplacian construction in M2 (L4), we treat `weight` as the
    edge weight `A_{ij}` directly. Self-loops are dropped because the
    Laplacian `L = D - A` ignores the diagonal.
    """
    if not mcool_path.exists():
        raise FileNotFoundError(f"Hi-C mcool not found: {mcool_path}")

    c = _open_mcool(mcool_path, resolution_bp)

    chroms_in_cooler = list(c.chromnames)
    if chrom_whitelist is not None:
        keep_set = set(chrom_whitelist)
        chroms_to_fetch = [ch for ch in chroms_in_cooler if ch in keep_set]
        if not chroms_to_fetch:
            _LOG.warning(
                "chrom_whitelist=%s has no overlap with cooler chroms %s — empty edge table.",
                tuple(chrom_whitelist), tuple(chroms_in_cooler)[:5],
            )
    else:
        chroms_to_fetch = chroms_in_cooler

    # If anchor_regions is supplied, filter it through the chrom_whitelist too —
    # otherwise the region path could fetch chroms that the user intended to skip.
    effective_regions: tuple[tuple[str, int, int], ...] | None = None
    if anchor_regions is not None:
        chrom_lengths = {str(chrom): int(length) for chrom, length in c.chromsizes.items()}
        clipped_regions: list[tuple[str, int, int]] = []
        n_clipped = 0
        n_dropped = 0
        for chrom, start, end in anchor_regions:
            if chrom not in chroms_to_fetch:
                n_dropped += 1
                continue
            chrom_len = chrom_lengths[chrom]
            clipped_start = max(0, int(start))
            clipped_end = min(chrom_len, int(end))
            if clipped_end <= clipped_start:
                n_dropped += 1
                continue
            if clipped_start != start or clipped_end != end:
                n_clipped += 1
            clipped_regions.append((chrom, clipped_start, clipped_end))

        kept = tuple(clipped_regions)
        if len(kept) < len(anchor_regions):
            _LOG.info(
                "Anchor regions: %d/%d kept after chrom_whitelist/bounds filtering",
                len(kept), len(anchor_regions),
            )
        if n_clipped:
            _LOG.warning(
                "Anchor regions: %d clipped to cooler chromosome bounds; %d dropped",
                n_clipped, n_dropped,
            )
        effective_regions = kept

    _LOG.info(
        "Hi-C streaming: file=%s resolution=%dbp tissue=%s chroms=%d "
        "regions=%s cis_only=%s balance=%s max_dist=%s top_k=%s",
        mcool_path.name, resolution_bp, tissue, len(chroms_to_fetch),
        len(effective_regions) if effective_regions is not None else "whole-chrom",
        cis_only, balance, max_distance_bp, top_k_per_node,
    )

    pixels = _stream_pixels(
        c,
        chroms_to_fetch=tuple(chroms_to_fetch),
        anchor_regions=effective_regions,
        balance=balance,
        cis_only=cis_only,
        weight_threshold=weight_threshold,
        max_distance_bp=max_distance_bp,
        max_pixels_per_chunk=max_pixels_per_chunk,
    )

    # Opt-in per-node top-k AFTER concat (last-resort sparsifier).
    if top_k_per_node is not None and len(pixels) > 0:
        before_n = len(pixels)
        pixels = _top_k_per_node(pixels, top_k_per_node)
        _LOG.info(
            "Top-k-per-node filter (k=%d): %d → %d pixels",
            top_k_per_node, before_n, len(pixels),
        )

    # Global safety cap (opt-in only — biology-impacting due to chrom-size bias).
    if max_pixels is not None and len(pixels) > max_pixels:
        _LOG.warning(
            "Global nlargest(max_pixels=%d) applied — INTRODUCES chrom-size bias "
            "(long chromosomes win the top-N ranking).  Consider raising the cap.",
            max_pixels,
        )
        pixels = pixels.nlargest(max_pixels, "weight")

    df = pl.from_pandas(pixels)

    # Drop self-loops (NaN/threshold already filtered in _stream_pixels).
    if df.height > 0:
        df = df.filter(
            ~((pl.col("chrom1") == pl.col("chrom2"))
              & (pl.col("start1") == pl.col("start2")))
        )

        df = df.with_columns(
            (pl.col("chrom1") + pl.lit(":") + pl.col("start1").cast(pl.String)).alias("node_a"),
            (pl.col("chrom2") + pl.lit(":") + pl.col("start2").cast(pl.String)).alias("node_b"),
            pl.lit(tissue).alias("tissue"),
            pl.lit(resolution_bp).cast(pl.Int32).alias("resolution_bp"),
            pl.col("weight").cast(pl.Float32),
        ).select("tissue", "node_a", "node_b", "weight", "resolution_bp")
    else:
        # Empty result — return canonical empty schema.
        df = pl.DataFrame(schema={
            "tissue": pl.String,
            "node_a": pl.String,
            "node_b": pl.String,
            "weight": pl.Float32,
            "resolution_bp": pl.Int32,
        })

    _LOG.info(
        "Hi-C %s resolution=%dbp tissue=%s → %d edges (threshold=%.3g, cis_only=%s)",
        mcool_path.name, resolution_bp, tissue, df.height, weight_threshold, cis_only,
    )
    return df


def _stream_pixels(
    c: cooler.Cooler,
    *,
    chroms_to_fetch: tuple[str, ...],
    anchor_regions: tuple[tuple[str, int, int], ...] | None,
    balance: bool,
    cis_only: bool,
    weight_threshold: float,
    max_distance_bp: int | None,
    max_pixels_per_chunk: int | None,
) -> pd.DataFrame:
    """Stream Hi-C pixels with immediate per-chunk filter.

    Three dispatch modes (priority order):

    1. ``anchor_regions`` is set → fetch each ``(chrom, start, end)`` region
       independently (cooler's native region API).  Trans contacts are
       implicitly excluded when each fetch is a single region.
    2. ``cis_only=True`` (default) → one fetch per chromosome from
       ``chroms_to_fetch``.
    3. ``cis_only=False`` → all chrom-pair combinations (:math:`O(K^2)`,
       not recommended for desktop RAM).

    Peak memory is one chunk's pixel table at a time — not the whole
    genome.  Each chunk is filtered for NaN, weight threshold, max distance,
    and (optionally) capped by ``max_pixels_per_chunk`` before being added
    to ``out_chunks``.

    Column naming: cooler ≥0.8 returns the ICE/KR-balanced weight as a column
    named ``balanced`` when ``balance=True, as_pixels=True``; we rename it to
    ``weight`` for downstream consistency.  For ``balance=False`` we use the
    raw ``count`` column as the weight.
    """
    if not cis_only and len(chroms_to_fetch) > 1 and anchor_regions is None:
        _LOG.warning(
            "cis_only=False with %d chromosomes → %d fetches; expect high RAM.",
            len(chroms_to_fetch), len(chroms_to_fetch) ** 2,
        )

    out_chunks: list[pd.DataFrame] = []
    selector = c.matrix(balance=balance, as_pixels=True, join=True)

    if anchor_regions is not None:
        # Region-restricted fetch (Step 5e Stage B2 opt-in).
        for region in anchor_regions:
            chunk = _fetch_one_region(
                selector, region, None, balance,
                weight_threshold, max_distance_bp, max_pixels_per_chunk,
            )
            if chunk is not None and len(chunk) > 0:
                out_chunks.append(chunk)
    elif cis_only:
        for chrom in chroms_to_fetch:
            chunk = _fetch_one_region(
                selector, chrom, None, balance,
                weight_threshold, max_distance_bp, max_pixels_per_chunk,
            )
            if chunk is not None and len(chunk) > 0:
                out_chunks.append(chunk)
    else:
        for ci in chroms_to_fetch:
            for cj in chroms_to_fetch:
                chunk = _fetch_one_region(
                    selector, ci, cj, balance,
                    weight_threshold, max_distance_bp, max_pixels_per_chunk,
                )
                if chunk is not None and len(chunk) > 0:
                    out_chunks.append(chunk)

    if not out_chunks:
        return pd.DataFrame(columns=[
            "chrom1", "start1", "end1", "chrom2", "start2", "end2", "weight",
        ])
    return pd.concat(out_chunks, ignore_index=True)


def _fetch_one_region(
    selector: object,
    ci: str | tuple[str, int, int],
    cj: str | None,
    balance: bool,
    weight_threshold: float,
    max_distance_bp: int | None,
    max_pixels_per_chunk: int | None,
) -> pd.DataFrame | None:
    """Fetch one cooler region and apply immediate filters.

    ``ci`` accepts:
      - ``"chr1"``                         — whole chromosome (cis)
      - ``("chr1", 1_000_000, 3_000_000)`` — explicit region (cis)
    ``cj`` (optional) accepts ``"chr2"`` for trans fetch.
    """
    label = f"{ci}" if cj is None else f"{ci}-{cj}"
    try:
        if cj is None:
            chunk = selector.fetch(ci)  # type: ignore[attr-defined]
        else:
            chunk = selector.fetch(ci, cj)  # type: ignore[attr-defined]
    except (KeyError, ValueError) as exc:
        _LOG.debug("Skipping %s: %s", label, exc)
        return None

    chunk = cast(pd.DataFrame, chunk)

    # Normalise weight column name.  cooler ≥0.8 uses 'balanced' for the
    # ICE/KR-corrected weight; unbalanced fetch returns raw 'count'.
    if "balanced" in chunk.columns and "weight" not in chunk.columns:
        chunk = chunk.rename(columns={"balanced": "weight"})
    elif not balance and "weight" not in chunk.columns and "count" in chunk.columns:
        chunk = chunk.rename(columns={"count": "weight"})

    if "weight" not in chunk.columns:
        _LOG.warning(
            "Region %s has no recognised weight column (got %s) — skipping.",
            label, list(chunk.columns),
        )
        return None

    # 1) NaN + threshold filter (always applied).
    mask = chunk["weight"].notna() & (chunk["weight"] > weight_threshold)
    chunk = chunk.loc[mask]

    # 2) Distance filter (opt-in via max_distance_bp).
    if max_distance_bp is not None and len(chunk) > 0:
        # Distance is meaningful only for cis pairs (same chrom).
        cis_mask = chunk["chrom1"] == chunk["chrom2"]
        within = (chunk["start2"] - chunk["start1"]).abs() <= max_distance_bp
        # Keep trans pairs as-is (they will be dropped only if cis_only=False
        # path is used, which is itself discouraged); for cis, enforce within.
        keep = (~cis_mask) | (cis_mask & within)
        chunk = chunk.loc[keep]

    # 3) Per-chunk top-k cap (chrom-balanced when applied per-chrom).
    if max_pixels_per_chunk is not None and len(chunk) > max_pixels_per_chunk:
        chunk = chunk.nlargest(max_pixels_per_chunk, "weight")

    _LOG.info(
        "  Hi-C %s: %d pixels kept (threshold=%.3g, max_dist=%s)",
        label, len(chunk), weight_threshold, max_distance_bp,
    )
    return chunk


def _top_k_per_node(pixels: pd.DataFrame, k: int) -> pd.DataFrame:
    """Last-resort sparsifier: keep an edge if either endpoint ranks it in
    its top-k strongest contacts.

    Each pixel is a row indexed by an integer.  We group by both endpoints
    independently and take ``nlargest(k, "weight")``; the union of the two
    index sets is the kept rows.  This is symmetric (edge (a,b) and (b,a)
    are treated as one row in cooler's upper-triangular pixel table).

    Biology note: this is the **largest-risk** sparsifier in the Step 5e
    toolkit because it may drop sub-threshold real loops.  Use only when
    Stage A and B1/B2 are insufficient, and validate via A/B comparison.
    """
    if len(pixels) == 0 or k <= 0:
        return pixels
    a = (pixels.groupby(["chrom1", "start1"], group_keys=False, sort=False)
                .apply(lambda g: g.nlargest(k, "weight")))
    b = (pixels.groupby(["chrom2", "start2"], group_keys=False, sort=False)
                .apply(lambda g: g.nlargest(k, "weight")))
    keep_idx = a.index.union(b.index)
    return pixels.loc[keep_idx]
