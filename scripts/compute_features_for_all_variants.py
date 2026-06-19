r"""Assemble the L5 feature matrix for every (variant, tissue) in the M1 universe.

For each (variant, tissue):
1. Pull the cached AlphaGenome Tier S scores (score_variant scalars) for the
   ag__* block, and (for the graph lens only) the raw δ_m Zarr arrays.
2. Extract per-modality 1 Mb binned signal from user-placed BigWig and compute
   the 8 DFT features (`epispectra.spectral.features`).
3. Build the E-P contact graph for the tissue (`epispectra.graph.laplacian`)
   and compute the 4 graph-spectral features (`epispectra.graph.features`).
4. (Optional) attach the locus-level SuSiE-RSS fine-mapping result + GPW / AGW
   wavelet features (v0.3.1) if per-locus fits and feature parquets exist.
5. Concatenate via `epispectra.features.assemble.assemble_feature_vector`.

Output: a single Parquet at `epispectra_data/processed/features/all.parquet`,
ready for M3's CV splitter + LightGBM training.

Run (single bigWig — one DFT block):
    uv run python scripts/compute_features_for_all_variants.py \\
        --universe epispectra_data/interim/parquet/variants/universe.parquet \\
        --tissue IMR90 \\
        --bigwig epispectra_data/raw/epigenome/encode/ENCSR_cortex_atac/signal.bigWig \\
        --hic    epispectra_data/raw/contact/4dn/4DNES_cortex_hic/contact_map.mcool

Run (v0.3.4 multi-bigWig — one DFT block per mark via a track manifest):
    # track_manifest.tsv (tab-separated):
    #   modality   mark      bigwig_path
    #   atac       ATAC      .../atac.bigWig
    #   H3K27ac    H3K27ac   .../h3k27ac.bigWig
    #   H3K4me1    H3K4me1   .../h3k4me1.bigWig
    #   H3K4me3    H3K4me3   .../h3k4me3.bigWig
    #   CTCF       CTCF      .../ctcf.bigWig
    uv run python scripts/compute_features_for_all_variants.py \\
        --universe epispectra_data/interim/parquet/variants/universe.parquet \\
        --tissue GM12878 --track-manifest track_manifest.tsv \\
        --hic    epispectra_data/raw/contact/4dn/4DNES_gm12878_hic/contact_map.mcool

Each mark becomes a separate ``dft_<modality>__*`` block — signals are never
summed before the DFT.  Panel marks (``--dft-panel``, default the 5 ENCODE
marks above) with no bigWig in the manifest emit an all-NaN block so the column
schema is identical across cell lines (LightGBM 4.5.x routes NaN natively).
"""

from __future__ import annotations

import os

# Must be set before importing numpy/scipy/sklearn/pandas or project modules
_THREAD_ENV = {
    "OPENBLAS_NUM_THREADS": "1",
    "GOTO_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "BLIS_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "OMP_THREAD_LIMIT": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "MKL_DYNAMIC": "FALSE",
    "OMP_DYNAMIC": "FALSE",
}

for key, value in _THREAD_ENV.items():
    os.environ.setdefault(key, value)

import gc
import shutil
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl
import scipy.sparse as sp
import typer

# Best-effort: `resource` is POSIX-only (Linux/macOS/WSL).  Windows fallback
# returns None for RSS, which simply hides the field in tqdm's postfix.
try:
    import resource as _resource
except ImportError:  # pragma: no cover - Windows path
    _resource = None  # type: ignore[assignment]

from tqdm import tqdm
from tqdm.contrib.logging import logging_redirect_tqdm

from epispectra.alphagenome.cache import read_case_a_zarr_group, read_zarr_array
from epispectra.alphagenome.scores_cache import load_or_build_schema, read_scores
from epispectra.data.chrom_baseline import load_chrom_baseline
from epispectra.data.chrom_bounds import (
    load_chrom_sizes_from_bigwig,
    safe_dft_window,
    safe_hic_anchor,
)
from epispectra.data.dft_tracks import (
    DFT_CANONICAL_MARKS,
    DftTrack,
    parse_track_manifest,
    resolve_dft_panel,
)
from epispectra.data.encode import bigwig_to_binned_signal
from epispectra.data.hic import load_mcool_to_edges
from epispectra.features.assemble import (
    assemble_feature_dict,
    assemble_feature_vector,  # noqa: F401  re-exported for downstream tests
)
from epispectra.finemap.io import load_finemap_fits, rebuild_finemap_result_from_row
from epispectra.graph.features import compute_graph_features
from epispectra.graph.laplacian import (
    build_ep_graph,
    combinatorial_laplacian,
    rescaled_laplacian,
)
from epispectra.ingest.parquet_writer import write_parquet_atomic
from epispectra.spectral.features import compute_all_dft_features
from epispectra.spectral.signal_cache import write_signal
from epispectra.util.logging import append_run_log, get_logger
from epispectra.util.paths import (
    AG_SCORES_CACHE_ROOT,
    ALPHAGENOME_CACHE_ROOT,
    CHROM_BASELINE_PARQUET,
    PROCESSED_ROOT,
    SIGNAL_CACHE_ROOT,
)
from epispectra.util.seeds import SEED, set_global_seed

# AlphaGenome v0.6.1 emits a 1,048,576-bp (2^20 ≈ 1 Mb) sequence window centered
# on the variant.  The graph-signal mapping derives bp/sample from THIS window
# (not from a hardcoded bin size), so it is correct for base-resolution
# (1,048,576,) AND any future binned cache over the same span.  If AlphaGenome's
# sequence length ever changes, update ONLY this constant.
_AG_SEQUENCE_LENGTH_BP = 1_048_576


_LOG = get_logger("compute_features")
app = typer.Typer(no_args_is_help=True)


def _parse_variant_id(variant_id: str) -> tuple[str, int, str, str]:
    parts = variant_id.split("_")
    if len(parts) != 4:
        raise ValueError(f"malformed variant_id: {variant_id!r}")
    return parts[0], int(parts[1]), parts[2], parts[3]


def _coerce_delta_to_1d_bins(delta_track: np.ndarray) -> np.ndarray:
    """Collapse an AlphaGenome δ array to a 1-D genomic-coordinate signal.

    Handles base-resolution tracks such as (1048576, 1) and bin-resolution
    tracks such as (1000, k).  The genomic-coordinate axis is identified by a
    known length; multiple tracks are averaged over the non-genomic axes.
    """
    arr = np.asarray(delta_track, dtype=np.float64)
    arr = np.squeeze(arr)
    if arr.ndim == 1:
        return arr

    preferred_lengths = (1_048_576, 1_000_000, 8192, 1000, 1024)
    for target in preferred_lengths:
        axes = [i for i, s in enumerate(arr.shape) if s == target]
        if axes:
            arr = np.moveaxis(arr, axes[0], 0)
            return np.nanmean(arr.reshape(arr.shape[0], -1), axis=1)

    # Fallback: longest axis = genomic coordinate, but fail loudly if implausible.
    arr = np.moveaxis(arr, int(np.argmax(arr.shape)), 0)
    out = np.nanmean(arr.reshape(arr.shape[0], -1), axis=1)
    if out.size < 1000:
        raise ValueError(
            f"Cannot infer genomic-coordinate axis from delta shape="
            f"{np.asarray(delta_track).shape}"
        )
    return out


def _ag_delta_for_modality(
    variant_id: str,
    tissue: str,
    model_version: str,
    modality: str,
    cache_root: Path,
) -> np.ndarray | None:
    """Load ONE cached AlphaGenome δ modality (canonical delta effect).

    Mirrors `_ag_modalities_for_variant`'s dual-schema read (effect-only array
    OR case_a ref/alt/delta group → delta) for a single modality.  The graph
    lens consumes ONLY ATAC (blueprint 05 §2.4); rna_seq / chip_histone /
    contact_maps already enter the model via Tier S `ag__*` (ag_scores) and the
    precomputed AGW parquet, so reading their raw δ Zarr here produced zero
    features and ~4x the Zarr I/O.  Returns None on cache miss.
    """
    try:
        try:
            return read_zarr_array(
                variant_id, tissue, model_version, modality, root=cache_root
            )
        except Exception:
            try:
                bundle = read_case_a_zarr_group(
                    variant_id, tissue, model_version, modality, root=cache_root
                )
                return bundle["delta"]
            except FileNotFoundError:
                raise
            except Exception as group_exc:
                raise RuntimeError(
                    "AlphaGenome cache exists but cannot be read as either "
                    f"effect-only array or ref/alt/delta group: "
                    f"variant={variant_id}, tissue={tissue}, modality={modality}"
                ) from group_exc
    except FileNotFoundError:
        _LOG.warning(
            "AG δ cache miss: %s @ %s @ %s — graph signal will be empty",
            variant_id, tissue, modality,
        )
        return None


def _ag_scores_for_variant(
    variant_id: str,
    tissue: str,
    model_version: str,
    scores_root: Path,
) -> pl.DataFrame | None:
    """Load the cached Tier S (score_variant) frame for one (variant, tissue).

    Returns ``None`` when no score parquet exists for the pair (i.e. the
    scores precompute has not been run for it) so the caller can skip the
    variant, matching the legacy "no AG cached → skip" behaviour.
    """
    try:
        return read_scores(variant_id, tissue, model_version, root=scores_root)
    except FileNotFoundError:
        return None


def _build_anchor_regions(
    variants_df: pl.DataFrame,
    half_bp: int,
    chrom_sizes: dict[str, int],
) -> tuple[tuple[str, int, int], ...]:
    """Merge per-variant ±half_bp windows into disjoint (chrom, start, end) regions.

    Pure-stdlib sort + linear scan — avoids pyranges 1.x API drift and adds no
    dependency.  Called only when ``--hic-anchor-half-bp`` is set (Stage B2
    opt-in); the default is whole-chromosome fetch.

    Parameters
    ----------
    variants_df:
        DataFrame with a ``variant_id`` column shaped as ``chrN_pos_ref_alt``.
    half_bp:
        Half-width of the window in base pairs.  Standard literature values:
        1_000_000 (ENCODE-rE2G, scABC) to 2_000_000 (ABC default cis radius).

    Returns
    -------
    tuple of ``(chrom, start, end)`` triples, sorted by chrom then start,
    with overlapping intervals merged.
    """
    by_chrom: dict[str, list[tuple[int, int]]] = {}
    for vid in variants_df["variant_id"].to_list():
        chrom, pos_s, *_ = vid.split("_")
        pos = int(pos_s)
        start, end = safe_hic_anchor(chrom, pos, half_bp, chrom_sizes)
        by_chrom.setdefault(chrom, []).append((start, end))
    merged: list[tuple[str, int, int]] = []
    for chrom in sorted(by_chrom):
        ivs = sorted(by_chrom[chrom])
        cur_s, cur_e = ivs[0]
        for s, e in ivs[1:]:
            if s <= cur_e:
                cur_e = max(cur_e, e)
            else:
                merged.append((chrom, cur_s, cur_e))
                cur_s, cur_e = s, e
        merged.append((chrom, cur_s, cur_e))
    return tuple(merged)


def _chrom_sizes_from_cooler(mcool_path: Path, resolution_bp: int) -> dict[str, int]:
    """Read chromosome sizes from a .mcool/.cool file without loading pixels."""
    import cooler  # type: ignore[import-untyped]

    uri = (
        f"{mcool_path}::resolutions/{resolution_bp}"
        if mcool_path.suffix == ".mcool"
        else str(mcool_path)
    )
    c = cooler.Cooler(uri)
    return {str(chrom): int(length) for chrom, length in c.chromsizes.items()}


def _warn_chrom_size_mismatches(
    left: dict[str, int],
    right: dict[str, int],
    *,
    left_name: str,
    right_name: str,
) -> None:
    common = sorted(set(left) & set(right))
    mismatches = [
        (chrom, left[chrom], right[chrom])
        for chrom in common
        if int(left[chrom]) != int(right[chrom])
    ]
    if mismatches:
        preview = ", ".join(f"{c}:{a}!={b}" for c, a, b in mismatches[:5])
        _LOG.warning(
            "Chromosome size mismatch between %s and %s for %d shared chroms: %s",
            left_name,
            right_name,
            len(mismatches),
            preview,
        )


@app.command()
def compute(
    universe: Path = typer.Option(
        Path("epispectra_data/interim/parquet/variants/universe.parquet"),
        "--universe",
    ),
    tissue: str = typer.Option(..., "--tissue", help="EpiSpectra tissue label, e.g. IMR90"),
    bigwig: Path | None = typer.Option(
        None,
        "--bigwig",
        help="BigWig for the DFT lens. Required if --skip-dft is False.",
    ),
    hic: Path | None = typer.Option(
        None,
        "--hic",
        help=".mcool for the graph lens. Required if --skip-graph is False.",
    ),
    bigwig_modality: str = typer.Option(
        "atac",
        "--bigwig-modality",
        help="Modality label for the DFT features (e.g. 'atac', 'h3k27ac').",
    ),
    mark: str | None = typer.Option(
        None,
        "--mark",
        help=(
            "Mark label matching the (tissue, mark, chromosome) key in "
            "`chrom_baseline.parquet` per v2.1_03 §11.1 (e.g. 'ATAC', 'H3K27ac'). "
            "If None, defaults to bigwig_modality uppercased (atac -> ATAC). "
            "Used only for the DFT pad-value lookup; mismatches silently fall back "
            "to in-bounds mean."
        ),
    ),
    track_manifest: Path | None = typer.Option(
        None,
        "--track-manifest",
        help=(
            "Tab-separated manifest of multiple DFT bigWigs (v0.3.4 multi-track). "
            "Columns: modality, mark, bigwig_path (one row per mark). Each mark "
            "becomes a separate dft_<modality>__* block — signals are NEVER summed "
            "before the DFT. Mutually exclusive with --bigwig (manifest wins). "
            "Panel marks (see --dft-panel) without a row are NaN-filled."
        ),
    ),
    dft_panel: str = typer.Option(
        ",".join(DFT_CANONICAL_MARKS),
        "--dft-panel",
        help=(
            "Comma-separated fixed DFT mark panel (the column schema) used in "
            "--track-manifest mode. Default is the 5 representative ENCODE marks "
            "(atac,H3K27ac,H3K4me1,H3K4me3,CTCF). Panel marks lacking a bigWig in "
            "the manifest emit an all-NaN block so the schema is stable across "
            "cell lines. Ignored in single --bigwig mode."
        ),
    ),
    chrom_baseline_parquet: Path = typer.Option(
        CHROM_BASELINE_PARQUET,
        "--chrom-baseline-parquet",
        help=(
            "Lookup table built by scripts/precompute_chrom_baseline.py. "
            "Missing file is fine; pad-value falls back to in-bounds mean."
        ),
    ),
    cache_signals: bool = typer.Option(
        True,
        "--cache-signals/--no-cache-signals",
        help=(
            "Persist each variant's binned signal to "
            "epispectra_data/interim/signal_cache/{tissue}/{modality}/{variant_id}.npy "
            "so P3 (DFT permutation) and P3b (padding-contribution) can replay it "
            "at sanity time without re-reading the BigWig.  ~4 kB per variant "
            "(N=1000 float32)."
        ),
    ),
    signal_cache_root: Path = typer.Option(
        SIGNAL_CACHE_ROOT,
        "--signal-cache-root",
    ),
    finemap_fits_path: Path | None = typer.Option(
        None,
        "--finemap-fits-path",
        help=(
            "Optional path to scripts/compute_susie_rss_fits.py output.  "
            "When provided, per-variant SuSiE-RSS features (pip, posterior_beta, "
            "cs_id, ...) are merged into the feature matrix.  When None or "
            "missing, the finemap__* columns are NaN-filled by "
            "assemble_feature_dict's stable-schema policy and P2 reports N/A."
        ),
    ),
    gpw_features_path: Path | None = typer.Option(
        None,
        "--gpw-features-path",
        help=(
            "Optional path to scripts/wavelet/compute_wavelet_features.py GPW "
            "output (v0.3.2: one row per variant; 16 locus-broadcast + 12 "
            "variant-anchored + 6 metadata + 3 provenance cols).  Variants "
            "outside any fine-mapped locus get NaN-filled gpw__* columns."
        ),
    ),
    agw_features_path: Path | None = typer.Option(
        None,
        "--agw-features-path",
        help=(
            "Optional path to scripts/wavelet/compute_wavelet_features.py AGW "
            "output (one row per variant, tissue).  Missing pairs get "
            "NaN-filled agw__* blocks."
        ),
    ),
    dft_features_path: Path | None = typer.Option(
        None,
        "--dft-features-path",
        help=(
            "Optional long-format DFT cache produced by "
            "scripts/features/precompute_dft_features.py. When provided, "
            "the assembler reconstructs dft_per_modality and boundary metadata "
            "from parquet and does not read BigWigs in the per-variant loop."
        ),
    ),
    window_bp: int = typer.Option(
        1_000_000,
        "--window-bp",
        help="Width of the DFT window (default 1 Mb).",
    ),
    bin_size_bp: int = typer.Option(
        1000,
        "--bin-size-bp",
        help="DFT bin width (default 1 kb).",
    ),
    hic_resolution_bp: int = typer.Option(10_000, "--hic-resolution-bp"),
    model_version: str = typer.Option("alphagenome-0.6.1", "--model-version"),
    cache_root: Path = typer.Option(ALPHAGENOME_CACHE_ROOT, "--cache-root"),
    scores_cache_root: Path = typer.Option(
        AG_SCORES_CACHE_ROOT,
        "--scores-cache-root",
        help=(
            "Root of the Tier S score_variant() cache (v0.3.3), populated by "
            "scripts/alphagenome/precompute_alphagenome.py --target scores. "
            "Distinct from --cache-root (the ref/alt/delta Zarr cache AGW + the "
            "graph lens still consume)."
        ),
    ),
    out: Path = typer.Option(
        PROCESSED_ROOT / "features" / "all.parquet",
        "--out",
    ),
    skip_dft: bool = typer.Option(False, "--skip-dft"),
    skip_graph: bool = typer.Option(False, "--skip-graph"),
    limit_variants: int | None = typer.Option(
        None,
        "--limit-variants",
        help="Process only the first N variants. Useful for smoke tests / RAM checks.",
    ),
    hic_anchor_half_bp: int | None = typer.Option(
        None,
        "--hic-anchor-half-bp",
        help=(
            "[Stage B2 opt-in, default OFF / biology-preserving] "
            "Restrict Hi-C fetch to merged ±N bp windows around each variant. "
            "Drops contacts in intergenic deserts far from any variant. "
            "Suggested value when needed: 2_000_000 (paired with --hic-max-distance-bp 2_000_000). "
            "Only enable if whole-chrom Stage A exceeds desktop RAM/runtime."
        ),
    ),
    hic_max_distance_bp: int | None = typer.Option(
        None,
        "--hic-max-distance-bp",
        help=(
            "[Stage B1 opt-in, default OFF / biology-preserving] "
            "Drop Hi-C edges with |start2 - start1| > N bp. "
            "EpiMap mean E-G distance is ~84 kb, ENCODE-rE2G ~160 kb; "
            "setting 2_000_000 drops <1% of canonical E-P loops. "
            "Lowest-risk biology compromise among Stage B/C opt-ins."
        ),
    ),
    hic_top_k_per_node: int | None = typer.Option(
        None,
        "--hic-top-k-per-node",
        help=(
            "[Stage C opt-in, default OFF / biology-preserving] "
            "Keep an Hi-C edge if either endpoint ranks it in its top-k strongest "
            "contacts.  Largest biology risk in the toolkit — may drop sub-threshold "
            "real loops.  Requires explicit Stage-A-vs-C A/B validation before use. "
            "Suggested value if forced: 30."
        ),
    ),
    hic_max_pixels_per_chunk: int | None = typer.Option(
        1_500_000,
        "--hic-max-pixels-per-chunk",
        help=(
            "Per-chrom (or per-region) safety cap on Hi-C pixels.  "
            "Chromosome-balanced — does NOT introduce chrom-size bias.  "
            "Lower to ~600_000 for memory-constrained machines (<12 GB RAM)."
        ),
    ),
    hic_max_pixels: int | None = typer.Option(
        None,
        "--hic-max-pixels",
        help=(
            "[default OFF / biology-preserving] "
            "Global cap on total Hi-C pixels via nlargest(N, weight).  "
            "INTRODUCES chrom-size bias (long chromosomes win the top-N ranking).  "
            "Default None preserves biology; opt in only as a last-resort memory cap."
        ),
    ),
    batch_size: int = typer.Option(
        500,
        "--batch-size",
        help=(
            "Variants per shard parquet.  Each shard is written and the in-RAM batch "
            "cleared, so peak RAM stays at ~batch_size * ~20 KB instead of growing "
            "with N_variants.  500 is a good default on 16 GB desktops; tighten to "
            "200 for <12 GB RAM or push to 1000 on lab servers."
        ),
    ),
    shard_dir: Path | None = typer.Option(
        None,
        "--shard-dir",
        help=(
            "Directory for intermediate shard parquets.  Default: "
            "epispectra_data/interim/feature_shards/{tissue}/.  Use a stable path "
            "(not /tmp) so partial progress survives a process kill.  Cleaned up "
            "only after the final merge succeeds."
        ),
    ),
    n_threads: int = typer.Option(
        4,
        "--n-threads",
        help=(
            "Parallel workers for per-variant feature assembly.  The per-variant "
            "body is I/O-bound (BigWig + AlphaGenome Zarr reads), so a "
            "ThreadPoolExecutor hides disk latency without copying the shared "
            "graph Laplacian or chrom_baseline_lookup.  Each worker opens its own "
            "pyBigWig / Zarr handle, so concurrent reads are safe.  Per-variant "
            "math is independent (no cross-variant statistic), so output rows are "
            "bit-identical to the n_threads=1 fast path — only completion order "
            "differs, which is re-sorted by variant_id before the atomic write.  "
            "1 disables parallelism (regression-safe fallback).  4 is a safe default "
            "for 16 GB desktops; raise to 8-16 on the 88-core lab server."
        ),
    ),
    max_memory_gb: float = typer.Option(
        13.0,
        "--max-memory-gb",
        help=(
            "Soft RAM ceiling (psutil.virtual_memory().used / 2**30).  When "
            "exceeded, new task submissions pause 0.5 s and retry until in-flight "
            "workers free RAM.  Matches scripts/compute_susie_rss_fits.py adaptive "
            "throttle.  Default 13.0 leaves ~3 GB headroom on a 16 GB workstation; "
            "raise to 200+ on the lab server.  Ignored when --n-threads 1."
        ),
    ),
) -> None:
    """Compute the assembled feature parquet for one tissue."""
    set_global_seed(SEED)
    _LOG.info("Computing features: tissue=%s, universe=%s, out=%s", tissue, universe, out)

    # v0.3.3 Tier S: load the per-tissue fixed AG column schema once, so every
    # variant emits the same ag__* columns (NaN-filled for missing tracks).
    tier_s_schema = load_or_build_schema(tissue, model_version, root=scores_cache_root)
    if not tier_s_schema:
        _LOG.warning(
            "Tier S schema for tissue=%s is empty (no scores under %s). The "
            "ag__* block will be empty — run precompute_alphagenome.py "
            "--target scores first.",
            tissue,
            scores_cache_root,
        )
    else:
        _LOG.info("Tier S schema for tissue=%s: %d AG columns", tissue, len(tier_s_schema))

    variants_df = pl.read_parquet(universe)
    _LOG.info("Universe: %d variants", variants_df.height)

    if limit_variants is not None:
        variants_df = variants_df.head(limit_variants)
        _LOG.info(
            "--limit-variants=%d: processing first %d variants only",
            limit_variants,
            variants_df.height,
        )

    # v0.3.4 multi-track DFT: resolve either the manifest (multi-block) or the
    # legacy single --bigwig (1-block) into a fixed panel order + the subset of
    # marks that actually have a bigWig.  Panel marks without a track are
    # NaN-filled per variant, keeping the dft_<mark>__* schema stable.
    parsed_manifest: list[DftTrack] | None = (
        parse_track_manifest(track_manifest) if track_manifest is not None else None
    )
    dft_panel_marks = tuple(m.strip() for m in dft_panel.split(",") if m.strip())
    panel_order, tracks_by_modality = resolve_dft_panel(
        track_manifest=parsed_manifest,
        bigwig=bigwig,
        bigwig_modality=bigwig_modality,
        mark=mark,
        dft_panel=dft_panel_marks,
    )

    if not skip_dft and not tracks_by_modality and dft_features_path is None:
        raise typer.BadParameter(
            "Provide --track-manifest/--bigwig, or provide --dft-features-path, "
            "unless --skip-dft is set"
        )

    if not skip_graph and hic is None:
        raise typer.BadParameter("--hic is required unless --skip-graph is set")

    # Fail fast on a missing bigWig path (clear error before the variant loop).
    for modality_label, track in tracks_by_modality.items():
        if not track.bigwig_path.exists():
            raise typer.BadParameter(
                f"bigWig for DFT mark {modality_label!r} not found: {track.bigwig_path}"
            )

    # Chromosome sizes: load from the first available track; cross-check the
    # rest so a mismatched-assembly bigWig in the manifest is surfaced early.
    chrom_sizes: dict[str, int] = {}
    if tracks_by_modality:
        first_modality = next(iter(tracks_by_modality))
        chrom_sizes = load_chrom_sizes_from_bigwig(
            tracks_by_modality[first_modality].bigwig_path
        )
        _LOG.info(
            "Loaded chromosome sizes from BigWig (%s): %d chroms",
            first_modality,
            len(chrom_sizes),
        )
        for modality_label, track in tracks_by_modality.items():
            if modality_label == first_modality:
                continue
            _warn_chrom_size_mismatches(
                chrom_sizes,
                load_chrom_sizes_from_bigwig(track.bigwig_path),
                left_name=f"BigWig[{first_modality}]",
                right_name=f"BigWig[{modality_label}]",
            )

    # v2.1 §3.2 fallback chain: chrom_baseline -> in-bounds mean -> 0.0.
    # The lookup is keyed by (tissue, mark, chromosome); each DFT track carries
    # its own mark, so all panel marks share this one lookup table.
    chrom_baseline_lookup = load_chrom_baseline(chrom_baseline_parquet)
    if not chrom_baseline_lookup:
        _LOG.warning(
            "No chrom_baseline lookup loaded (path=%s); ALL truncated variants "
            "will use in-bounds-mean padding (v2.1 fallback branch b). Run "
            "scripts/precompute_chrom_baseline.py for blueprint compliance.",
            chrom_baseline_parquet,
        )
    if hic is not None:
        hic_chrom_sizes = _chrom_sizes_from_cooler(hic, hic_resolution_bp)
        if chrom_sizes:
            _warn_chrom_size_mismatches(
                chrom_sizes,
                hic_chrom_sizes,
                left_name="BigWig",
                right_name="Hi-C",
            )
        else:
            chrom_sizes = hic_chrom_sizes
            _LOG.info("Loaded chromosome sizes from Hi-C: %d chroms", len(chrom_sizes))

    # Build the contact graph once for the tissue (re-used per variant).
    graph = None
    if not skip_graph and hic is not None:
        # Stage A default: chrom_whitelist (from variant universe) + cis_only + balance.
        # All sparsification opt-ins (anchor / max_distance / top_k / max_pixels) are
        # off by default — biology-preserving baseline.
        chrom_whitelist = tuple(
            sorted({v.split("_")[0] for v in variants_df["variant_id"].to_list()})
        )
        _LOG.info(
            "Hi-C will be restricted to %d chromosomes from variant universe: %s",
            len(chrom_whitelist),
            chrom_whitelist,
        )

        # Optional Stage B2: build merged anchor regions only when user opts in.
        anchor_regions: tuple[tuple[str, int, int], ...] | None = None
        if hic_anchor_half_bp is not None:
            anchor_regions = _build_anchor_regions(
                variants_df,
                half_bp=hic_anchor_half_bp,
                chrom_sizes=chrom_sizes,
            )
            total_bp = sum(e - s for _, s, e in anchor_regions)
            _LOG.warning(
                "Hi-C anchor restriction ENABLED (OPT-IN, biology trade-off): "
                "%d merged intervals × ~%.1f Mb total, half_bp=%d",
                len(anchor_regions),
                total_bp / 1e6,
                hic_anchor_half_bp,
            )

        # Surface all opt-in sparsifiers in the log so post-hoc audits can see
        # them in the manifest without parsing CLI history.
        if hic_max_distance_bp is not None:
            _LOG.warning(
                "Hi-C max_distance_bp=%d ENABLED (OPT-IN, drops long-range cis contacts)",
                hic_max_distance_bp,
            )
        if hic_top_k_per_node is not None:
            _LOG.warning(
                "Hi-C top_k_per_node=%d ENABLED (OPT-IN, LAST-RESORT — A/B validate)",
                hic_top_k_per_node,
            )
        if hic_max_pixels is not None:
            _LOG.warning(
                "Hi-C max_pixels=%d ENABLED (OPT-IN, INTRODUCES chrom-size bias)",
                hic_max_pixels,
            )

        edges = load_mcool_to_edges(
            hic,
            tissue=tissue,
            resolution_bp=hic_resolution_bp,
            chrom_whitelist=chrom_whitelist,
            cis_only=True,  # E-P regulation is cis (blueprint v2_03 §11.1)
            balance=True,  # ICE-balanced weights (4DN convention)
            anchor_regions=anchor_regions,  # None by default — whole-chrom path
            max_distance_bp=hic_max_distance_bp,
            top_k_per_node=hic_top_k_per_node,
            max_pixels=hic_max_pixels,
            max_pixels_per_chunk=hic_max_pixels_per_chunk,
        )
        graph = build_ep_graph(edges, tissue=tissue, resolution_bp=hic_resolution_bp)
        del edges  # free the ~28.8M-edge frame (~1.5–2 GB) before the loop
        gc.collect()
        _LOG.info("Built E-P graph: |V|=%d", graph.n_nodes)
        graph_node_set = set(graph.node_ids)

        # Pre-compute the spectral basis (L, L_tilde, lambda_max) ONCE per
        # graph.  Without this, compute_graph_features rebuilds the Laplacian
        # and runs scipy.sparse.linalg.eigsh (Lanczos) per variant — on a
        # 206k-node graph that is minutes/variant → hours wasted across 11k
        # variants.  The basis depends on the graph only, not on the variant,
        # so this is a pure refactor (same math, input, less duplicate calculations).
        t0 = time.perf_counter()
        _LOG.info("Pre-computing spectral basis (Lanczos on |V|=%d)...", graph.n_nodes)
        L_full = combinatorial_laplacian(graph)
        L_tilde_full, lam_max_full = rescaled_laplacian(L_full)
        graph_spectral: tuple[sp.csr_matrix, sp.csr_matrix, float] | None = (
            L_full,
            L_tilde_full,
            lam_max_full,
        )
        _LOG.info(
            "Spectral basis ready in %.2fs: lambda_max=%.4f, nnz(L)=%d",
            time.perf_counter() - t0,
            lam_max_full,
            L_full.nnz,
        )
    else:
        graph_spectral = None
        graph_node_set = set()

    # ----- Streaming shard layout (Step 5f) ---------------------------------
    # Variant loop accumulates plain dicts (cheap) in `batch_dicts`; every
    # `batch_size` variants we materialise ONE Polars DataFrame, write it as a
    # shard parquet, and clear the batch.  Peak RAM ~ batch_size * 20 KB
    # instead of N_variants * 500 KB (which silently OOM-killed the 11k run).
    if shard_dir is None:
        shard_dir = Path("epispectra_data/interim/feature_shards") / tissue
    shard_dir.mkdir(parents=True, exist_ok=True)
    # Clear stale shards from a prior failed run — partial-resume is deferred
    # to a future Step 5g; for now we always start clean.
    for stale in shard_dir.glob("shard_*.parquet"):
        stale.unlink()

    # ----- DFT failure sentinel: NaN, NOT zero ------------------------------
    # `safe_dft_window` is designed to clip-and-pad subtelomeric / chromosome-end
    # variants to a fixed N=1000 window, so the DFT computation should NEVER
    # raise ValueError on biology-legitimate input — the except branch below
    # is purely defensive against unexpected bugs (e.g. variant chromosome
    # missing from BigWig header, malformed coordinates).
    #
    # When such an unexpected failure DOES happen we still need every row to
    # carry the same DFT column set (fixed schema → cheap shard merge), but
    # we MUST NOT zero-fill: 0.0 for F_1..F_8 silently impersonates a
    # legitimate "DFT was computed and all frequency power is exactly zero"
    # signal, which the model would learn from as real biology.  Using NaN
    # instead makes the failure mode explicit:
    #   * LightGBM (4.5.x) handles NaN natively as a missing-value category
    #     in tree splits (`use_missing=True` default), so the model can learn
    #     "if dft_<modality>__F_1 is NaN, the DFT lens is unavailable here".
    #   * `PerModalityStandardizer` uses polars mean/std which skip NaN by
    #     default, so the train-fold normalisation statistics are unaffected.
    #   * Boundary metadata is also NaN — `truncated_left=0.0` would lie
    #     about "the window was not truncated" when in fact we never even
    #     evaluated it.
    #
    # This restores the biology-honest contract telo.txt established for
    # subtelomeric variants: never skip, never silently zero-fill.
    DFT_FEATURE_KEYS = tuple([f"F_{i + 1}" for i in range(8)] + ["k_star", "f_bar"])
    DFT_NANS: dict[str, float] = {k: float("nan") for k in DFT_FEATURE_KEYS}

    DFT_BOUNDARY_NANS: dict[str, float] = {
        "truncated_left": float("nan"),
        "truncated_right": float("nan"),
        "coverage_frac": float("nan"),
        "pad_left_bins": float("nan"),
        "pad_right_bins": float("nan"),
        "dist_telomere_bp": float("nan"),
        # v2.1 B7 (model input): finite when DFT succeeded; NaN on defensive
        # failure path so the model can learn a missing-value branch.
        "pad_baseline": float("nan"),
    }
    DFT_BOUNDARY_KEYS = tuple(DFT_BOUNDARY_NANS.keys())

    # Pad-strategy distribution counters (logged to run_log at end of run per
    # v2.1 §3.2 audit requirement).
    pad_strategy_counts: dict[str, int] = {
        "chrom_baseline": 0,
        "inbounds_mean": 0,
        "zero": 0,
    }
    # v2.1 signal-cache write counter (logged for P3/P3b auditability).
    n_signals_cached: int = 0

    # v0.3.1 SuSiE-RSS + GPW + AGW lookups, keyed by variant_id (for finemap),
    # locus_id (for GPW), and (variant_id, tissue) (for AGW). Missing lookups
    # are NaN-filled by assemble_feature_dict via its stable-schema policy.
    finemap_lookup: dict[str, dict[str, object]] = {}
    if finemap_fits_path is not None and finemap_fits_path.exists():
        finemap_lookup = load_finemap_fits(finemap_fits_path)
        _LOG.info(
            "loaded %d SuSiE-RSS rows from %s",
            len(finemap_lookup),
            finemap_fits_path,
        )
    elif finemap_fits_path is not None:
        _LOG.warning(
            "Fine-map fits path %s does not exist; finemap__* columns will be NaN-filled",
            finemap_fits_path,
        )

    # GPW (v0.3.2): one row per VARIANT (was per-locus in v0.3.1; restructured
    # per v3_02 §2.2 and 연구자 C 의 2번째 글 — locus-once DWT + variant-many
    # readout).  Variants outside any fine-mapped locus get NaN-filled gpw__*
    # columns automatically via the assembler's stable-schema policy.
    gpw_lookup: dict[str, dict[str, float]] = {}
    if gpw_features_path is not None and gpw_features_path.exists():
        df_gpw = pl.read_parquet(gpw_features_path)
        for row in df_gpw.iter_rows(named=True):
            variant_id = str(row["variant_id"])
            gpw_lookup[variant_id] = {
                k: float(row[k])
                for k in row
                if k.startswith("gpw__")
                and row[k] is not None
                and isinstance(row[k], (int, float))
            }
        _LOG.info(
            "loaded %d GPW variant rows from %s", len(gpw_lookup), gpw_features_path
        )

    # AGW: one row per (variant, tissue), keyed by composite key.
    agw_lookup: dict[tuple[str, str], dict[str, float]] = {}
    if agw_features_path is not None and agw_features_path.exists():
        df_agw = pl.read_parquet(agw_features_path)
        for row in df_agw.iter_rows(named=True):
            key = (str(row["variant_id"]), str(row["tissue"]))
            agw_lookup[key] = {
                k: float(row[k])
                for k in row
                if k.startswith("agw__") and row[k] is not None
            }
        _LOG.info(
            "loaded %d AGW (variant, tissue) rows from %s",
            len(agw_lookup),
            agw_features_path,
        )

    # Pre-computed DFT cache lookup, keyed by variant_id.
    dft_cache_lookup: dict[str, dict[str, dict[str, dict[str, float]] | dict[str, str]]] = {}
    use_precomputed_dft = dft_features_path is not None

    if dft_features_path is not None:
        if not dft_features_path.exists():
            raise typer.BadParameter(f"--dft-features-path does not exist: {dft_features_path}")

        df_dft = pl.read_parquet(dft_features_path)
        required = {"variant_id", "tissue", "modality", "pad_strategy", *DFT_FEATURE_KEYS, *DFT_BOUNDARY_KEYS}
        missing = required - set(df_dft.columns)
        if missing:
            raise typer.BadParameter(
                f"--dft-features-path is missing required columns: {sorted(missing)}"
            )

        df_dft = df_dft.filter(pl.col("tissue") == tissue)
        for row in df_dft.iter_rows(named=True):
            vid = str(row["variant_id"])
            modality = str(row["modality"])
            entry = dft_cache_lookup.setdefault(
                vid,
                {"features": {}, "boundary": {}, "pad_strategy": {}},
            )
            entry["features"][modality] = {
                k: float(row[k]) if row[k] is not None else float("nan")
                for k in DFT_FEATURE_KEYS
            }
            entry["boundary"][modality] = {
                k: float(row[k]) if row[k] is not None else float("nan")
                for k in DFT_BOUNDARY_KEYS
            }
            entry["pad_strategy"][modality] = str(row.get("pad_strategy") or "unknown")

        _LOG.info(
            "loaded precomputed DFT cache: %d variants, %d rows from %s",
            len(dft_cache_lookup),
            df_dft.height,
            dft_features_path,
        )

    
    def _peak_rss_gb() -> float | None:
        if _resource is None:
            return None
        # On Linux ru_maxrss is in KB; on macOS it's bytes.  We assume Linux/WSL
        # for the EpiSpectra workflow.
        return _resource.getrusage(_resource.RUSAGE_SELF).ru_maxrss / 1_048_576

    def _flush_batch(
        batch: list[dict[str, object]],
        idx: int,
    ) -> int:
        """Write one batch as a shard parquet; return shard's row count."""
        if not batch:
            return 0
        shard_path = shard_dir / f"shard_{idx:05d}.parquet"
        pl.DataFrame(batch).write_parquet(shard_path, compression="zstd")
        return len(batch)

    batch_dicts: list[dict[str, object]] = []
    n_written = 0
    shard_idx = 0
    variant_ids = variants_df["variant_id"].to_list()

    def _local_delta_track_to_graph_signal(
        variant_id: str,
        delta_track: np.ndarray,
        graph_node_set: set[str],
        *,
        hic_resolution_bp: int,
        ag_track_window_bp: int = _AG_SEQUENCE_LENGTH_BP,
    ) -> dict[str, float]:
        """Map a local AlphaGenome ATAC δ track to Hi-C graph nodes.

        Aggregates the 1,048,576-bp base-resolution ATAC allelic effect to the
        contact graph's 10 kb node resolution by mean (x_g = mean_{s∈B_g} δ(s)) —
        a resolution projection, NOT a crop/skip.  Vectorized: ~105 unique Hi-C
        bins per 1 Mb window instead of a 1,048,576-iteration Python loop (the
        py-spy bottleneck).  Fixes the prior `ag_track_bin_size_bp=1000` bug that
        treated a 1 Mb track as a ~1 Gb window → null graph signal.
        """
        chrom, pos, _ref, _alt = _parse_variant_id(variant_id)

        delta = _coerce_delta_to_1d_bins(delta_track)
        n = int(delta.size)
        if n == 0:
            return {}

        # Physical bp per AlphaGenome sample: 1.0 for the (1048576,) base track;
        # window/n for any binned track over the same centered window.
        bp_per_sample = ag_track_window_bp / float(n)
        start_bp = float(pos) - (ag_track_window_bp / 2.0)

        finite = np.isfinite(delta)
        if not finite.any():
            return {}

        idx = np.arange(n, dtype=np.float64)
        sample_center_bp = start_bp + (idx + 0.5) * bp_per_sample
        hic_bin_start = (
            np.floor(sample_center_bp / float(hic_resolution_bp)).astype(np.int64)
            * int(hic_resolution_bp)
        )

        hic_bins = hic_bin_start[finite]
        values = delta[finite]

        uniq_bins, inverse = np.unique(hic_bins, return_inverse=True)
        sums = np.bincount(inverse, weights=values)
        counts = np.bincount(inverse)
        means = sums / np.maximum(counts, 1)

        # Only ~105 node_id strings created here, not 1,048,576.
        out: dict[str, float] = {}
        for b, m in zip(uniq_bins.tolist(), means.tolist()):
            node_id = f"{chrom}:{int(b)}"
            if node_id in graph_node_set:
                out[node_id] = float(m)
        return out
    
    def _process_one_variant(variant_id: str) -> dict[str, object] | None:
        """Worker: compute one variant's row + counter labels.

        Returns ``None`` when AlphaGenome cache misses for this variant.
        Otherwise returns ``{"row", "pad_strategy", "signal_cached"}`` so the
        main thread can aggregate the running counters without ever mutating
        shared state from inside the worker.

        Math is identical to the pre-parallel sequential body — per-variant
        outputs (F_1..F_8, graph features, pad_baseline) are independent of
        execution order.  Only counter accumulation moved out of the worker.
        """
        # v0.3.3 AlphaGenome contribution: Tier S score_variant() scalars.
        ag_scores = _ag_scores_for_variant(
            variant_id,
            tissue,
            model_version,
            scores_cache_root,
        )
        if ag_scores is None:
            _LOG.warning(
                "Skipping %s @ %s — no Tier S scores cached",
                variant_id,
                tissue,
            )
            return None

        # Raw δ_m arrays are still needed by the graph lens (ATAC per-node
        # signal) and underlie AGW; load them only when the graph lens runs.
        # Graph lens consumes ONLY the ATAC δ as the per-node signal x
        # (blueprint 05 §2.4).  Other modalities already enter via Tier S
        # (ag_scores, above) and the precomputed AGW parquet — see Q1.
        ag_delta_atac: np.ndarray | None = None
        if not skip_graph and graph is not None:
            ag_delta_atac = _ag_delta_for_modality(
                variant_id, tissue, model_version, "atac", cache_root,
            )

        # DFT lens: one independent block per panel mark (v0.3.4 multi-track).
        # Each (tissue, mark) is its own 1D signal x_n — signals are NEVER summed
        # before the DFT (category error: different assays, units, baselines).
        # Panel marks without a bigWig for this cell line get an all-NaN block so
        # the dft_<modality>__* schema is identical across cell lines.
        # Per-mark `safe_dft_window` normally succeeds for every in-chromosome
        # variant (clip-and-pad to fixed N); the ValueError branch is a
        # defensive NaN-fill that keeps the schema stable without pretending the
        # DFT was computed.
        dft_per_modality: dict[str, dict[str, float]] = {}
        dft_boundary_per_modality: dict[str, dict[str, float]] = {}
        pad_strategy_by_modality: dict[str, str] = {}
        signal_cached_local = False
        if not skip_dft and use_precomputed_dft:
            cached = dft_cache_lookup.get(variant_id)
            for modality_label in panel_order:
                if cached is None:
                    dft_per_modality[modality_label] = dict(DFT_NANS)
                    dft_boundary_per_modality[modality_label] = dict(DFT_BOUNDARY_NANS)
                    pad_strategy_by_modality[modality_label] = "dft_cache_miss"
                    continue

                dft_per_modality[modality_label] = dict(
                    cached["features"].get(modality_label, DFT_NANS)  # type: ignore[index, union-attr]
                )
                dft_boundary_per_modality[modality_label] = dict(
                    cached["boundary"].get(modality_label, DFT_BOUNDARY_NANS)  # type: ignore[index, union-attr]
                )
                pad_strategy_by_modality[modality_label] = str(
                    cached["pad_strategy"].get(modality_label, "dft_cache_miss")  # type: ignore[index, union-attr]
                )

        elif not skip_dft:
            chrom, pos, _ref, _alt = _parse_variant_id(variant_id)
            for modality_label in panel_order:
                # keep the existing BigWig code unchanged below this line

                track = tracks_by_modality.get(modality_label)
                if track is None:
                    # Panel mark with no public bigWig → all-NaN block.
                    dft_per_modality[modality_label] = dict(DFT_NANS)
                    dft_boundary_per_modality[modality_label] = dict(DFT_BOUNDARY_NANS)
                    pad_strategy_by_modality[modality_label] = "unavailable"
                    continue
                try:
                    # chrom_baseline lookup is per (tissue, mark, chrom); each
                    # mark carries its own pad baseline.
                    baseline_lookup = chrom_baseline_lookup.get(
                        (tissue, track.mark, chrom),
                    )
                    window = safe_dft_window(
                        chrom=chrom,
                        pos=pos,
                        window_bp=window_bp,
                        bin_size_bp=bin_size_bp,
                        chrom_sizes=chrom_sizes,
                        chrom_baseline=baseline_lookup,
                    )
                    # v2.1 §3.2 fallback: scalar pad_value when chrom_baseline
                    # is available, else the existing in-bounds-mean flag.
                    if window.pad_strategy == "chrom_baseline":
                        pad_value: float | str = window.pad_baseline
                    else:
                        pad_value = "inbounds_mean"
                    signal = bigwig_to_binned_signal(
                        track.bigwig_path,
                        chrom=window.chrom,
                        start=window.start,
                        end=window.end,
                        bin_size_bp=bin_size_bp,
                        pad_to_bins=window.n_bins_total,
                        pad_left_bins=window.pad_left_bins,
                        pad_right_bins=window.pad_right_bins,
                        pad_value=pad_value,
                    )
                    # Resolve B7 (model input) to a finite scalar:
                    # - chrom_baseline branch: use the looked-up value
                    # - inbounds_mean branch: compute from the inbounds slice
                    # - zero branch (no inbounds bins, degenerate): 0.0
                    if window.pad_strategy == "chrom_baseline":
                        pad_baseline_actual = float(window.pad_baseline)
                        pad_strategy_label = "chrom_baseline"
                    elif window.n_bins_inbounds > 0:
                        inbounds_slice = signal[
                            window.pad_left_bins : window.pad_left_bins
                            + window.n_bins_inbounds
                        ]
                        pad_baseline_actual = float(inbounds_slice.mean())
                        pad_strategy_label = "inbounds_mean"
                    else:
                        pad_baseline_actual = 0.0
                        pad_strategy_label = "zero"
                    pad_strategy_by_modality[modality_label] = pad_strategy_label
                    # Counter increment happens in _handle_result (main thread
                    # only) so workers never mutate shared state.

                    boundary_bins = max(
                        50,
                        window.pad_left_bins,
                        window.pad_right_bins,
                    )
                    dft_per_modality[modality_label] = compute_all_dft_features(
                        signal,
                        boundary_bins_override=boundary_bins,
                    )
                    # v2.1 signal cache: persist the N-bin vector so P3
                    # (permutation) + P3b (padding-contribution) can replay it
                    # at sanity time.  Best-effort: a disk-write failure logs and
                    # continues.  Keyed by (tissue, modality, variant_id) → no
                    # cross-mark or cross-worker filename collision.
                    if cache_signals:
                        try:
                            write_signal(
                                tissue=tissue,
                                modality=modality_label,
                                variant_id=variant_id,
                                signal=signal,
                                root=signal_cache_root,
                            )
                            signal_cached_local = True
                        except OSError as exc:
                            _LOG.warning(
                                "signal cache write failed for %s @ %s [%s]: %s",
                                variant_id,
                                tissue,
                                modality_label,
                                exc,
                            )
                    dft_boundary_per_modality[modality_label] = {
                        "truncated_left": float(window.truncated_left),
                        "truncated_right": float(window.truncated_right),
                        "coverage_frac": window.coverage_frac,
                        "pad_left_bins": float(window.pad_left_bins),
                        "pad_right_bins": float(window.pad_right_bins),
                        "dist_telomere_bp": float(window.dist_telomere_bp),
                        "pad_baseline": pad_baseline_actual,
                    }
                except ValueError as exc:
                    # Defensive fallback only.  `safe_dft_window` is meant to
                    # prevent ValueError for chromosome-end variants, so any
                    # failure here indicates an unexpected bug (e.g. chrom
                    # missing from this mark's BigWig header).  NaN-fill marks
                    # the block as "DFT unavailable" without injecting fake
                    # zero-frequency-power signal.
                    _LOG.warning(
                        "DFT unexpectedly failed for %s [%s]: %s — writing NaN "
                        "markers (variant NOT skipped; safe_dft_window should "
                        "normally prevent this)",
                        variant_id,
                        modality_label,
                        exc,
                    )
                    dft_per_modality[modality_label] = dict(DFT_NANS)
                    dft_boundary_per_modality[modality_label] = dict(DFT_BOUNDARY_NANS)
                    pad_strategy_by_modality[modality_label] = "dft_failed"

        # Graph lens: variant node = nearest Hi-C bin (chrom:start_bp).
        # graph_spectral is a tuple of immutable scipy.sparse matrices
        # shared read-only across workers — compute_graph_features only
        # reads, never mutates.
        graph_features: dict[str, float] = {}
        if not skip_graph and graph is not None:
            chrom, pos, _ref, _alt = _parse_variant_id(variant_id)
            bin_start = (pos // hic_resolution_bp) * hic_resolution_bp
            variant_node = f"{chrom}:{bin_start}"
            if variant_node in graph_node_set:
                sig_per_node: dict[str, float] = {}
                if ag_delta_atac is not None:
                    sig_per_node = _local_delta_track_to_graph_signal(
                        variant_id=variant_id,
                        delta_track=ag_delta_atac,
                        graph_node_set=graph_node_set,
                        hic_resolution_bp=hic_resolution_bp,
                        ag_track_window_bp=_AG_SEQUENCE_LENGTH_BP,
                    )
                graph_features = compute_graph_features(
                    variant_node,
                    sig_per_node,
                    graph,
                    spectral=graph_spectral,
                )
            else:
                _LOG.debug(
                    "variant %s bin %s not in graph",
                    variant_id,
                    variant_node,
                )
                # Empty dict → `_graph_columns` emits NaN for all four
                # graph features (per its missing-key policy).  This is
                # biology-honest: a variant whose locus bin is absent
                # from the contact graph has UNDEFINED graph features,
                # not "graph signal computed and was zero".  NaN lets
                # LightGBM learn a missing-value branch for these
                # variants instead of mistaking them for low-energy
                # graph signal.
                graph_features = {}

        finemap_row = finemap_lookup.get(variant_id)
        finemap_result = (
            rebuild_finemap_result_from_row(finemap_row) if finemap_row is not None else None
        )
        # GPW lookup (v0.3.2): per-variant. Same key as AGW pattern.
        gpw_features = gpw_lookup.get(variant_id)
        # AGW lookup: pull per-(variant, tissue) features.
        agw_features = agw_lookup.get((variant_id, tissue))

        row_dict = assemble_feature_dict(
            variant_id=variant_id,
            tissue=tissue,
            ag_scores=ag_scores,
            tier_s_schema=tier_s_schema,
            dft_per_modality=dft_per_modality,
            dft_boundary_per_modality=dft_boundary_per_modality,
            graph_features=graph_features,
            finemap_result=finemap_result,
            gpw_features=gpw_features,
            agw_features=agw_features,
        )

        chrom, pos, ref, alt = _parse_variant_id(variant_id)
        row_dict.update(
            {
                "chromosome": chrom,
                "position": pos,
                "ref": ref,
                "alt": alt,
            }
        )
        # v2.1 §4.1: per-mark pad_strategy is stored alongside the features for
        # reproducibility but is NOT a model input.  Each is a string column, so
        # the downstream numeric-column filter in train_full_pipeline.py drops
        # all `pad_strategy_*` automatically from feature_cols.
        if not skip_dft:
            for modality_label in panel_order:
                row_dict[f"pad_strategy_{modality_label}"] = pad_strategy_by_modality.get(
                    modality_label, "unknown"
                )

        return {
            "row": row_dict,
            "pad_strategy": pad_strategy_by_modality,
            "signal_cached": signal_cached_local,
        }

    def _handle_result(
        variant_id: str,
        result: dict[str, object] | None,
        pbar: tqdm,
    ) -> None:
        """Main-thread aggregator.

        Touches ``batch_dicts``, ``pad_strategy_counts``, ``n_signals_cached``,
        ``shard_idx``, ``n_written`` — all of which live in the enclosing
        ``compute`` scope and are touched ONLY from this function (and the
        outer flush), keeping the parallel path lock-free.
        """
        nonlocal n_signals_cached, shard_idx, n_written
        if result is None:
            return
        batch_dicts.append(result["row"])  # type: ignore[arg-type]
        # v0.3.4: pad_strategy is now a per-mark dict; count every mark's label.
        pad_labels = result["pad_strategy"]
        if isinstance(pad_labels, dict):
            for label in pad_labels.values():
                if isinstance(label, str):
                    pad_strategy_counts[label] = pad_strategy_counts.get(label, 0) + 1
        if result["signal_cached"]:
            n_signals_cached += 1

        if len(batch_dicts) >= batch_size:
            n_in_shard = _flush_batch(batch_dicts, shard_idx)
            n_written += n_in_shard
            shard_idx += 1
            batch_dicts.clear()
            gc.collect()
            rss_gb = _peak_rss_gb()
            postfix: dict[str, object] = {"shards": shard_idx}
            if rss_gb is not None:
                postfix["peak_rss_gb"] = f"{rss_gb:.2f}"
            pbar.set_postfix(postfix)
            _LOG.info(
                "Wrote shard %d (cumulative %d / %d variants, %.1f%%)",
                shard_idx,
                n_written,
                len(variant_ids),
                100.0 * n_written / max(1, len(variant_ids)),
            )

    with logging_redirect_tqdm():
        pbar = tqdm(
            total=len(variant_ids),
            desc=f"Assembling features [{tissue}]",
            unit=" variant",
            smoothing=0.1,  # gentler EMA → ETA stabilises after ~50 variants
        )
        if n_threads <= 1:
            # Sequential fast path — behaviour identical to the pre-parallel
            # implementation, kept verbatim so callers that don't opt in get
            # zero behavioural change.
            for variant_id in variant_ids:
                try:
                    res = _process_one_variant(variant_id)
                except Exception as exc:
                    _LOG.error(
                        "Feature assembly failed for %s @ %s: %s",
                        variant_id,
                        tissue,
                        exc,
                    )
                    res = None
                _handle_result(variant_id, res, pbar)
                pbar.update(1)
        else:
            # Thread parallelism (NOT process/fork).  Why:
            #  * fork() AFTER Polars(rayon) + cooler/HDF5 + zarr init copied
            #    their threadpool/global-lock state into children; the child's
            #    first Polars/HDF5 call dead-locked → 0/28920 completed.
            #  * Threads share the read-only graph + spectral basis with zero
            #    COW / pickling / fork hazard.  After the Fix 1–3 hot-path work,
            #    each variant is BigWig/Zarr/parquet I/O (releases the GIL) plus
            #    a few sparse mat-vecs, so threads overlap the I/O effectively.
            #  * _handle_result still runs ONLY on this main thread, so the
            #    shared batch_dicts / counters stay lock-free (unchanged).
            _LOG.info("Thread-parallel mode: n_threads=%d", n_threads)
            with ThreadPoolExecutor(max_workers=n_threads) as ex:
                futures: dict[Future[dict[str, object] | None], str] = {}
                vid_iter = iter(variant_ids)
                backlog_empty = False
                max_in_flight = max(n_threads * 2, n_threads + 4)

                while futures or not backlog_empty:
                    while not backlog_empty and len(futures) < max_in_flight:
                        try:
                            vid = next(vid_iter)
                            fut = ex.submit(_process_one_variant, vid)
                            futures[fut] = vid
                        except StopIteration:
                            backlog_empty = True

                    ready = [f for f in futures if f.done()]
                    if not ready:
                        time.sleep(0.02)
                        continue

                    for fut in ready:
                        vid = futures.pop(fut)
                        try:
                            res = fut.result()
                        except Exception as exc:
                            _LOG.error(
                                "Feature assembly failed for %s @ %s: %s",
                                vid, tissue, exc,
                            )
                            res = None
                        _handle_result(vid, res, pbar)
                        pbar.update(1)

        pbar.close()

        # Flush remaining variants in the final partial batch.
        if batch_dicts:
            n_in_shard = _flush_batch(batch_dicts, shard_idx)
            n_written += n_in_shard
            shard_idx += 1
            batch_dicts.clear()
            gc.collect()
            _LOG.info(
                "Wrote final shard %d (cumulative %d / %d variants)",
                shard_idx,
                n_written,
                len(variant_ids),
            )

    if n_written == 0:
        raise RuntimeError(
            "No feature rows assembled.  Check that the AlphaGenome cache is "
            "populated for the requested tissue "
            "(run scripts/precompute_alphagenome.py first).",
        )

    # ----- Merge shards into the final parquet ------------------------------
    # All shards share the same schema (fixed by `assemble_feature_dict` +
    # DFT zero-fill on failure), so `pl.scan_parquet(...).collect()` works
    # cleanly.  We fall back to `pl.concat(diagonal_relaxed)` if scan fails
    # (extreme defensive — should not happen with fixed schema).
    shard_paths = sorted(shard_dir.glob("shard_*.parquet"))
    _LOG.info("Merging %d shards into final parquet → %s", len(shard_paths), out)
    try:
        merged_df = pl.scan_parquet(
            str(shard_dir / "shard_*.parquet"),
        ).collect()
    except pl.exceptions.ComputeError as exc:
        _LOG.warning(
            "scan_parquet merge failed (%s); falling back to diagonal_relaxed concat",
            exc,
        )
        parts = [pl.read_parquet(p) for p in shard_paths]
        merged_df = pl.concat(parts, how="diagonal_relaxed")

    # Re-impose deterministic row order: under --n-threads > 1 shards are
    # written in completion order, not submission order.  Sorting by
    # variant_id makes the output parquet byte-equivalent across sequential
    # and parallel runs (per the biology-honest reproducibility contract).
    if "variant_id" in merged_df.columns:
        merged_df = merged_df.sort("variant_id")

    write_parquet_atomic(merged_df, out)
    _LOG.info("Wrote %d feature rows → %s", merged_df.height, out)

    # Only clean up shards AFTER atomic write succeeds — preserves work on failure.
    shutil.rmtree(shard_dir, ignore_errors=True)

    append_run_log(
        {
            "phase": "M2",
            "step": "compute_features_for_all_variants",
            "tissue": tissue,
            "n_variants_input": variants_df.height,
            "n_variants_with_features": merged_df.height,
            "out_path": str(out),
            "skip_dft": skip_dft,
            "skip_graph": skip_graph,
            "ag_feature_mode": "tier_s",
            "tier_s_n_columns": len(tier_s_schema),
            "scores_cache_root": str(scores_cache_root),
            "hic_anchor_half_bp": hic_anchor_half_bp,
            "hic_max_distance_bp": hic_max_distance_bp,
            "hic_top_k_per_node": hic_top_k_per_node,
            "hic_max_pixels_per_chunk": hic_max_pixels_per_chunk,
            "hic_max_pixels": hic_max_pixels,
            "batch_size": batch_size,
            "n_threads": n_threads,
            "max_memory_gb": max_memory_gb,
            "n_shards": shard_idx,
            "shard_dir": str(shard_dir),
            # v2.1 boundary-handling audit per docs/v2.1_04 §5 check #6.
            # v0.3.4 multi-track DFT: fixed panel + which marks had a bigWig.
            "dft_panel": list(panel_order),
            "dft_tracks_provided": sorted(tracks_by_modality),
            "dft_track_marks": {m: t.mark for m, t in tracks_by_modality.items()},
            "chrom_baseline_parquet": str(chrom_baseline_parquet),
            "signal_cache_root": str(signal_cache_root),
            "signal_cache_n_written": n_signals_cached,
            "chrom_baseline_rows_loaded": len(chrom_baseline_lookup),
            "pad_strategy_counts": pad_strategy_counts,
            "dft_features_path": str(dft_features_path) if dft_features_path is not None else None,
            "use_precomputed_dft": use_precomputed_dft,
        }
    )


if __name__ == "__main__":
    app()