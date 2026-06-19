r"""Precompute EpiSpectra DFT-lens features for a fixed variant universe and tissue.

This script computes the exact same DFT lens used inside
`scripts/compute_features_for_all_variants.py`, but stores the result once as a
long-format parquet:

    variant_id | tissue | modality | mark | F_1..F_8 | k_star | f_bar |
    truncated_left | truncated_right | coverage_frac | pad_left_bins |
    pad_right_bins | dist_telomere_bp | pad_baseline | pad_strategy

Why long format?  It avoids depending on the final assembler's column-prefix
policy.  The feature assembler can reconstruct `dft_per_modality` and
`dft_boundary_per_modality` from this file and then call `assemble_feature_dict`
unchanged.

Biology/math contract:
- one independent BigWig signal per mark; signals are never pooled across marks
- same `safe_dft_window` boundary handling
- same `bigwig_to_binned_signal` extraction
- same `compute_all_dft_features` implementation
- same NaN sentinel policy for unavailable/failed marks

The parallel backend is process-based, not thread-based, to avoid the pyBigWig /
Python GIL bottleneck observed in the main feature assembler.

```bash
uv run python scripts/features/precompute_dft_features.py \
  --universe epispectra_data/processed/ground_truth/mpravardb_variant_level_anypos/alphagenome_track_universes/variants.train_allpos_1to1neg.parquet \
  --tissue GM12878 \
  --track-manifest epispectra_data/raw/epigenome/encode/GM12878/track_manifest.tsv \
  --chrom-baseline-parquet epispectra_data/interim/boundary/chrom_baseline.parquet \
  --out epispectra_data/processed/features/mpra_gm12878_primary/dft_features.GM12878.train_allpos_1to1neg.long.parquet \
  --n-workers 16 \
  --batch-size 256 \
  --multiprocessing-start spawn \
  --no-cache-signals

```
"""

from __future__ import annotations

import os

_THREAD_ENV = {
    "OPENBLAS_NUM_THREADS": "1",
    "GOTO_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "BLIS_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "OMP_THREAD_LIMIT": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "POLARS_MAX_THREADS": "1",
    "MKL_DYNAMIC": "FALSE",
    "OMP_DYNAMIC": "FALSE",
}
for key, value in _THREAD_ENV.items():
    os.environ.setdefault(key, value)

import gc
import multiprocessing as mp
import shutil
import time
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from pathlib import Path
from typing import Any

import polars as pl
import typer
from tqdm import tqdm
from tqdm.contrib.logging import logging_redirect_tqdm

from epispectra.data.chrom_baseline import load_chrom_baseline
from epispectra.data.chrom_bounds import load_chrom_sizes_from_bigwig, safe_dft_window
from epispectra.data.dft_tracks import (
    DFT_CANONICAL_MARKS,
    DftTrack,
    parse_track_manifest,
    resolve_dft_panel,
)
from epispectra.data.encode import bigwig_to_binned_signal
from epispectra.ingest.parquet_writer import write_parquet_atomic
from epispectra.spectral.features import compute_all_dft_features
from epispectra.spectral.signal_cache import write_signal
from epispectra.util.logging import append_run_log, get_logger
from epispectra.util.paths import CHROM_BASELINE_PARQUET, SIGNAL_CACHE_ROOT
from epispectra.util.seeds import SEED, set_global_seed

_LOG = get_logger("precompute_dft_features")
app = typer.Typer(no_args_is_help=True)

DFT_FEATURE_KEYS = tuple([f"F_{i + 1}" for i in range(8)] + ["k_star", "f_bar"])
DFT_BOUNDARY_KEYS = (
    "truncated_left",
    "truncated_right",
    "coverage_frac",
    "pad_left_bins",
    "pad_right_bins",
    "dist_telomere_bp",
    "pad_baseline",
)
DFT_NANS: dict[str, float] = {k: float("nan") for k in DFT_FEATURE_KEYS}
DFT_BOUNDARY_NANS: dict[str, float] = {k: float("nan") for k in DFT_BOUNDARY_KEYS}

# Worker globals.  Initialised by _init_worker to avoid pickling big lookup data
# with every submitted chunk.
_G_TISSUE: str
_G_PANEL_ORDER: tuple[str, ...]
_G_TRACKS: dict[str, dict[str, str]]
_G_CHROM_SIZES: dict[str, int]
_G_CHROM_BASELINE: dict[tuple[str, str, str], float]
_G_WINDOW_BP: int
_G_BIN_SIZE_BP: int
_G_CACHE_SIGNALS: bool
_G_SIGNAL_CACHE_ROOT: Path


def _parse_variant_id(variant_id: str) -> tuple[str, int, str, str]:
    parts = variant_id.split("_")
    if len(parts) != 4:
        raise ValueError(f"malformed variant_id: {variant_id!r}")
    return parts[0], int(parts[1]), parts[2], parts[3]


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


def _init_worker(config: dict[str, Any]) -> None:
    """Initialize process-local state for DFT workers.

    ProcessPoolExecutor supports initializer + initargs, not initkwargs.
    We pass one plain dict through initargs=(config,).
    """
    global _G_TISSUE, _G_PANEL_ORDER, _G_TRACKS, _G_CHROM_SIZES, _G_CHROM_BASELINE
    global _G_WINDOW_BP, _G_BIN_SIZE_BP, _G_CACHE_SIGNALS, _G_SIGNAL_CACHE_ROOT

    _G_TISSUE = str(config["tissue"])
    _G_PANEL_ORDER = tuple(config["panel_order"])
    _G_TRACKS = dict(config["tracks"])
    _G_CHROM_SIZES = dict(config["chrom_sizes"])
    _G_CHROM_BASELINE = dict(config["chrom_baseline"])
    _G_WINDOW_BP = int(config["window_bp"])
    _G_BIN_SIZE_BP = int(config["bin_size_bp"])
    _G_CACHE_SIGNALS = bool(config["cache_signals"])
    _G_SIGNAL_CACHE_ROOT = Path(str(config["signal_cache_root"]))


def _nan_row(variant_id: str, modality: str, mark: str, pad_strategy: str) -> dict[str, Any]:
    row: dict[str, Any] = {
        "variant_id": variant_id,
        "tissue": _G_TISSUE,
        "modality": modality,
        "mark": mark,
        "pad_strategy": pad_strategy,
    }
    row.update(DFT_NANS)
    row.update(DFT_BOUNDARY_NANS)
    return row


def _compute_dft_rows_for_variant(variant_id: str) -> tuple[list[dict[str, Any]], int]:
    rows: list[dict[str, Any]] = []
    n_signals_cached = 0
    chrom, pos, _ref, _alt = _parse_variant_id(variant_id)

    for modality_label in _G_PANEL_ORDER:
        track = _G_TRACKS.get(modality_label)
        if track is None:
            rows.append(_nan_row(variant_id, modality_label, modality_label, "unavailable"))
            continue

        track_mark = track["mark"]
        track_path = Path(track["bigwig_path"])

        try:
            baseline_lookup = _G_CHROM_BASELINE.get((_G_TISSUE, track_mark, chrom))
            window = safe_dft_window(
                chrom=chrom,
                pos=pos,
                window_bp=_G_WINDOW_BP,
                bin_size_bp=_G_BIN_SIZE_BP,
                chrom_sizes=_G_CHROM_SIZES,
                chrom_baseline=baseline_lookup,
            )

            if window.pad_strategy == "chrom_baseline":
                pad_value: float | str = window.pad_baseline
            else:
                pad_value = "inbounds_mean"

            signal = bigwig_to_binned_signal(
                track_path,
                chrom=window.chrom,
                start=window.start,
                end=window.end,
                bin_size_bp=_G_BIN_SIZE_BP,
                pad_to_bins=window.n_bins_total,
                pad_left_bins=window.pad_left_bins,
                pad_right_bins=window.pad_right_bins,
                pad_value=pad_value,
            )

            if window.pad_strategy == "chrom_baseline":
                pad_baseline_actual = float(window.pad_baseline)
                pad_strategy_label = "chrom_baseline"
            elif window.n_bins_inbounds > 0:
                inbounds_slice = signal[
                    window.pad_left_bins : window.pad_left_bins + window.n_bins_inbounds
                ]
                pad_baseline_actual = float(inbounds_slice.mean())
                pad_strategy_label = "inbounds_mean"
            else:
                pad_baseline_actual = 0.0
                pad_strategy_label = "zero"

            boundary_bins = max(50, window.pad_left_bins, window.pad_right_bins)
            dft_features = compute_all_dft_features(
                signal,
                boundary_bins_override=boundary_bins,
            )

            if _G_CACHE_SIGNALS:
                write_signal(
                    tissue=_G_TISSUE,
                    modality=modality_label,
                    variant_id=variant_id,
                    signal=signal,
                    root=_G_SIGNAL_CACHE_ROOT,
                )
                n_signals_cached += 1

            row: dict[str, Any] = {
                "variant_id": variant_id,
                "tissue": _G_TISSUE,
                "modality": modality_label,
                "mark": track_mark,
                "pad_strategy": pad_strategy_label,
                **{k: float(dft_features[k]) for k in DFT_FEATURE_KEYS},
                "truncated_left": float(window.truncated_left),
                "truncated_right": float(window.truncated_right),
                "coverage_frac": float(window.coverage_frac),
                "pad_left_bins": float(window.pad_left_bins),
                "pad_right_bins": float(window.pad_right_bins),
                "dist_telomere_bp": float(window.dist_telomere_bp),
                "pad_baseline": float(pad_baseline_actual),
            }
            rows.append(row)

        except Exception as exc:
            # Defensive fallback mirrors compute_features_for_all_variants.py:
            # do not skip the variant; mark this modality as unavailable with NaNs.
            _LOG.warning(
                "DFT failed for %s [%s/%s]: %s — writing NaN markers",
                variant_id,
                modality_label,
                track_mark,
                exc,
            )
            rows.append(_nan_row(variant_id, modality_label, track_mark, "dft_failed"))

    return rows, n_signals_cached


def _process_chunk(
    *,
    chunk_idx: int,
    variant_ids: list[str],
) -> tuple[int, int, int, list[dict[str, Any]]]:
    """Compute one chunk in a worker process.

    Important:
    - Worker processes do NOT write parquet.
    - Main process writes shards serially to avoid Polars/Rust async executor
      panics under many concurrent process writers.
    """
    out_rows: list[dict[str, Any]] = []
    n_signals_cached = 0

    for vid in variant_ids:
        rows, n_cached = _compute_dft_rows_for_variant(vid)
        out_rows.extend(rows)
        n_signals_cached += n_cached

    return chunk_idx, len(variant_ids), n_signals_cached, out_rows


def _chunks(items: list[str], size: int) -> list[list[str]]:
    return [items[i : i + size] for i in range(0, len(items), size)]


@app.command()
def main(
    universe: Path = typer.Option(..., "--universe"),
    tissue: str = typer.Option(..., "--tissue"),
    out: Path = typer.Option(..., "--out"),
    bigwig: Path | None = typer.Option(None, "--bigwig"),
    bigwig_modality: str = typer.Option("atac", "--bigwig-modality"),
    mark: str | None = typer.Option(None, "--mark"),
    track_manifest: Path | None = typer.Option(None, "--track-manifest"),
    dft_panel: str = typer.Option(
        ",".join(DFT_CANONICAL_MARKS),
        "--dft-panel",
    ),
    chrom_baseline_parquet: Path = typer.Option(
        CHROM_BASELINE_PARQUET,
        "--chrom-baseline-parquet",
    ),
    window_bp: int = typer.Option(1_000_000, "--window-bp"),
    bin_size_bp: int = typer.Option(1000, "--bin-size-bp"),
    limit_variants: int | None = typer.Option(None, "--limit-variants"),
    n_workers: int = typer.Option(8, "--n-workers"),
    batch_size: int = typer.Option(
        100,
        "--batch-size",
        help=(
            "Variants per worker task/shard. Smaller values give faster progress "
            "feedback and avoid long-running BigWig chunks. Use 5-20 for smoke/debug; "
            "increase to 50-100 only after throughput is validated."
        ),
    ),
    shard_dir: Path | None = typer.Option(None, "--shard-dir"),
    multiprocessing_start: str = typer.Option(
        "spawn",
        "--multiprocessing-start",
        help="Use spawn or forkserver. spawn is safest for pyBigWig/GIL isolation.",
    ),
    cache_signals: bool = typer.Option(
        False,
        "--cache-signals/--no-cache-signals",
        help="Optionally write per-variant binned signals for P3/P3b audits. Default off for speed.",
    ),
    signal_cache_root: Path = typer.Option(SIGNAL_CACHE_ROOT, "--signal-cache-root"),
) -> None:
    set_global_seed(SEED)
    t0 = time.perf_counter()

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
    if not tracks_by_modality:
        raise typer.BadParameter("Provide --track-manifest or --bigwig")

    for modality_label, track in tracks_by_modality.items():
        if not track.bigwig_path.exists():
            raise typer.BadParameter(
                f"bigWig for DFT mark {modality_label!r} not found: {track.bigwig_path}"
            )

    first_modality = next(iter(tracks_by_modality))
    chrom_sizes = load_chrom_sizes_from_bigwig(tracks_by_modality[first_modality].bigwig_path)
    for modality_label, track in tracks_by_modality.items():
        if modality_label == first_modality:
            continue
        _warn_chrom_size_mismatches(
            chrom_sizes,
            load_chrom_sizes_from_bigwig(track.bigwig_path),
            left_name=f"BigWig[{first_modality}]",
            right_name=f"BigWig[{modality_label}]",
        )

    chrom_baseline_lookup = load_chrom_baseline(chrom_baseline_parquet)
    if not chrom_baseline_lookup:
        _LOG.warning(
            "No chrom_baseline lookup loaded (path=%s); truncated variants will use in-bounds mean fallback.",
            chrom_baseline_parquet,
        )

    variants_df = pl.read_parquet(universe).select("variant_id")
    if limit_variants is not None:
        variants_df = variants_df.head(limit_variants)
    variant_ids = [str(v) for v in variants_df["variant_id"].to_list()]

    if shard_dir is None:
        shard_dir = out.parent / f"_{out.stem}_dft_shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    for stale in shard_dir.glob("dft_shard_*.parquet"):
        stale.unlink()

    track_payload = {
        modality: {"mark": track.mark, "bigwig_path": str(track.bigwig_path)}
        for modality, track in tracks_by_modality.items()
    }
    chunks = _chunks(variant_ids, max(1, int(batch_size)))

    _LOG.info(
        "Precomputing DFT: tissue=%s variants=%d panel=%s provided=%s workers=%d batch_size=%d out=%s",
        tissue,
        len(variant_ids),
        list(panel_order),
        sorted(tracks_by_modality),
        n_workers,
        batch_size,
        out,
    )

    total_variants_done = 0
    total_signals_cached = 0
    completed_shards: list[str] = []
    max_in_flight = max(1, int(n_workers))  # at least one worker per shard

    ctx = mp.get_context(multiprocessing_start)
    with logging_redirect_tqdm():
        pbar = tqdm(total=len(variant_ids), desc=f"Precomputing DFT [{tissue}]", unit=" variant")
        worker_config: dict[str, Any] = {
            "tissue": tissue,
            "panel_order": tuple(panel_order),
            "tracks": track_payload,
            "chrom_sizes": chrom_sizes,
            "chrom_baseline": chrom_baseline_lookup,
            "window_bp": window_bp,
            "bin_size_bp": bin_size_bp,
            "cache_signals": cache_signals,
            "signal_cache_root": str(signal_cache_root),
        }

        with ProcessPoolExecutor(
            max_workers=max(1, int(n_workers)),
            mp_context=ctx,
            initializer=_init_worker,
            initargs=(worker_config,),
        ) as ex:
            futures: dict[Future[tuple[int, int, int, list[dict[str, Any]]]], tuple[int, float, int]] = {}
            chunk_iter = iter(enumerate(chunks))

            while len(futures) < max_in_flight:
                try:
                    chunk_idx, chunk = next(chunk_iter)
                except StopIteration:
                    break
                futures[
                    ex.submit(
                        _process_chunk,
                        chunk_idx=chunk_idx,
                        variant_ids=chunk,
                    )
                ] = (chunk_idx, time.perf_counter(), len(chunk))

            while futures:
                done, _pending = wait(futures, timeout=30.0, return_when=FIRST_COMPLETED)
                if not done:
                    elapsed = time.perf_counter() - t0
                    oldest = max(
                        (time.perf_counter() - submitted_at for _idx, submitted_at, _n in futures.values()),
                        default=0.0,
                    )
                    _LOG.info(
                        "DFT precompute waiting: %d / %d variants completed "
                        "(elapsed %.1fs, in_flight=%d, oldest_chunk=%.1fs, batch_size=%d)",
                        total_variants_done,
                        len(variant_ids),
                        elapsed,
                        len(futures),
                        oldest,
                        batch_size,
                    )
                    continue

                for fut in done:
                    chunk_idx, submitted_at, chunk_n = futures.pop(fut)
                    try:
                        _idx, n_done, n_cached, out_rows = fut.result()
                    except Exception as exc:
                        raise RuntimeError(f"DFT chunk {chunk_idx} failed") from exc

                    shard_path = shard_dir / f"dft_shard_{_idx:05d}.parquet"
                    pl.DataFrame(out_rows).write_parquet(shard_path, compression="zstd")

                    total_variants_done += n_done
                    total_signals_cached += n_cached
                    completed_shards.append(str(shard_path))
                    pbar.update(n_done)
                    elapsed = time.perf_counter() - t0
                    rate = total_variants_done / max(elapsed, 1e-9)
                    pbar.set_postfix({"rate": f"{rate:.2f}/s", "shards": len(completed_shards)})

                    try:
                        next_idx, next_chunk = next(chunk_iter)
                    except StopIteration:
                        continue
                    futures[
                        ex.submit(
                            _process_chunk,
                            chunk_idx=next_idx,
                            variant_ids=next_chunk,
                        )
                    ] = (next_idx, time.perf_counter(), len(next_chunk))
        pbar.close()

    shard_paths = sorted(Path(p) for p in completed_shards)
    if not shard_paths:
        raise RuntimeError("No DFT shards were produced")

    _LOG.info("Merging %d DFT shards -> %s", len(shard_paths), out)
    try:
        merged = pl.scan_parquet(str(shard_dir / "dft_shard_*.parquet")).collect()
    except pl.exceptions.ComputeError:
        merged = pl.concat([pl.read_parquet(p) for p in shard_paths], how="diagonal_relaxed")

    merged = merged.sort(["variant_id", "modality"])
    write_parquet_atomic(merged, out)
    shutil.rmtree(shard_dir, ignore_errors=True)
    gc.collect()

    _LOG.info(
        "Wrote %d DFT rows for %d variants -> %s in %.1fs",
        merged.height,
        merged["variant_id"].n_unique(),
        out,
        time.perf_counter() - t0,
    )

    append_run_log(
        {
            "phase": "M2",
            "step": "precompute_dft_features",
            "tissue": tissue,
            "n_variants_input": len(variant_ids),
            "n_dft_rows": merged.height,
            "out_path": str(out),
            "dft_panel": list(panel_order),
            "dft_tracks_provided": sorted(tracks_by_modality),
            "chrom_baseline_parquet": str(chrom_baseline_parquet),
            "window_bp": window_bp,
            "bin_size_bp": bin_size_bp,
            "n_workers": n_workers,
            "batch_size": batch_size,
            "cache_signals": cache_signals,
            "signal_cache_n_written": total_signals_cached,
        }
    )


if __name__ == "__main__":
    app()
