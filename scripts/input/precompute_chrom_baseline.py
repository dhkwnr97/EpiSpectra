r"""Build the (tissue, mark, chromosome) trimmed-mean baseline lookup.

Per `docs/v2.1_03_data_sources.md §11.1`, the DFT clip-and-pad pipeline reads
``epispectra_data/interim/boundary/chrom_baseline.parquet`` at startup and uses
the per-chromosome trimmed mean as the pad value for variants whose +/-500 kb
window extends past the chromosome end.  This script computes that table once
per (tissue, BigWig) pair.

Run:
    uv run python scripts/precompute_chrom_baseline.py \
        --bigwig epispectra_data/raw/epigenome/encode/ENCSR_cortex_atac/signal.bigWig \
        --tissue IMR90 --mark ATAC

The script is incremental: re-running for a new (tissue, mark) appends rows;
re-running for an existing (tissue, mark) replaces them.  The source BigWig's
SHA256 is stamped on every row for provenance, so a re-download with the same
filename does not silently masquerade as the old baseline.
"""

from __future__ import annotations

import fcntl
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import polars as pl
import typer

from epispectra.data.chrom_baseline import build_chrom_baseline_table
from epispectra.ingest.manifest import compute_sha256
from epispectra.ingest.parquet_writer import write_parquet_atomic
from epispectra.util.logging import append_run_log, get_logger
from epispectra.util.paths import CHROM_BASELINE_PARQUET

_LOG = get_logger("precompute_chrom_baseline")
app = typer.Typer(no_args_is_help=True)


@contextmanager
def _exclusive_file_lock(lock_path: Path) -> Iterator[None]:
    """Acquire an exclusive advisory lock for cross-process parquet merge/write."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("w") as lock_fh:
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)


@app.command()
def build(
    bigwig: Path = typer.Option(..., "--bigwig", help="Source BigWig (.bw / .bigWig)"),
    tissue: str = typer.Option(..., "--tissue", help="EpiSpectra tissue label, e.g. IMR90"),
    mark: str = typer.Option(
        ...,
        "--mark",
        help="Modality label matching v2.1_03 §11.1 schema (e.g. ATAC, H3K27ac, H3K9ac, H3K9me3)",
    ),
    out: Path = typer.Option(CHROM_BASELINE_PARQUET, "--out"),
    bin_size_bp: int = typer.Option(1000, "--bin-size-bp"),
    lower_pct: float = typer.Option(5.0, "--lower-pct"),
    upper_pct: float = typer.Option(95.0, "--upper-pct"),
    n_threads: int = typer.Option(
        4,
        "--n-threads",
        help=(
            "Parallel workers for per-chromosome BigWig reads (24 hg38 chroms). "
            "Each worker opens its own pyBigWig handle, so reads are concurrent-safe. "
            "Per-chrom trimmed mean is mathematically independent — output row order "
            "is re-imposed by _HG38_CHROMS index, so the parquet is byte-equivalent to "
            "the sequential path.  1 disables parallelism."
        ),
    ),
    max_memory_gb: float = typer.Option(
        13.0,
        "--max-memory-gb",
        help=(
            "Soft RAM ceiling (psutil.virtual_memory().used / 2**30).  When exceeded, "
            "new chromosome submissions pause 0.5 s and retry until in-flight workers "
            "free RAM.  Matches the adaptive-throttle pattern in compute_susie_rss_fits.py; "
            "default 13.0 leaves ~3 GB headroom on a 16 GB workstation."
        ),
    ),
) -> None:
    """Compute the (tissue, mark) trimmed-mean baseline and merge into ``out``."""
    if not bigwig.exists():
        raise typer.BadParameter(f"BigWig not found: {bigwig}", param_hint="--bigwig")

    _LOG.info("Computing chrom baseline for %s / %s from %s", tissue, mark, bigwig)
    sha = compute_sha256(bigwig)
    new_df = build_chrom_baseline_table(
        bigwig_path=bigwig,
        tissue=tissue,
        mark=mark,
        bigwig_sha256=sha,
        bin_size_bp=bin_size_bp,
        lower_pct=lower_pct,
        upper_pct=upper_pct,
        show_progress=True,
        n_threads=n_threads,
        max_memory_gb=max_memory_gb,
    )
    _LOG.info("New rows: %d", new_df.height)

    out.parent.mkdir(parents=True, exist_ok=True)
    lock_path = out.with_suffix(out.suffix + ".lock")

    with _exclusive_file_lock(lock_path):
        if out.exists():
            existing = pl.read_parquet(out)
            # Drop any prior rows for the same (tissue, mark) so re-runs replace cleanly.
            kept = existing.filter(~((pl.col("tissue") == tissue) & (pl.col("mark") == mark)))
            merged = pl.concat([kept, new_df], how="vertical")
            _LOG.info(
                "Merging under lock: %d kept + %d new = %d total rows",
                kept.height,
                new_df.height,
                merged.height,
            )
        else:
            merged = new_df
            _LOG.info("Creating new chrom_baseline parquet under lock: %s", out)

        write_parquet_atomic(merged, out)

    _LOG.info("Wrote chrom_baseline parquet: %s (%d rows)", out, merged.height)

    append_run_log(
        {
            "phase": "M2",
            "step": "precompute_chrom_baseline",
            "tissue": tissue,
            "mark": mark,
            "bigwig": str(bigwig),
            "bigwig_sha256": sha,
            "n_chroms_written": new_df.height,
            "out_path": str(out),
            "lower_pct": lower_pct,
            "upper_pct": upper_pct,
            "bin_size_bp": bin_size_bp,
            "n_threads": n_threads,
            "max_memory_gb": max_memory_gb,
        }
    )


if __name__ == "__main__":
    app()
