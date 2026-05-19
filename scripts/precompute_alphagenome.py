"""Pre-compute AlphaGenome inferences for the M1 variant universe.

Reads the variant universe parquet, loops over (variant, tissue, modality),
calls the AlphaGenome API once per (variant, tissue) (4 modalities per call),
and caches each modality's logFC array to a Zarr store. Resumable: existing
cached entries are skipped (`skip_existing=True` in `precompute_batch`).

Requires `$ALPHAGENOME_API_KEY` to be set. Run via:

    uv run python scripts/precompute_alphagenome.py \\
        --universe epispectra_data/interim/parquet/variants/universe.parquet \\
        --tissues cortex,IMR-90,LCL \\
        --n-workers 2
"""

from __future__ import annotations

import os
from pathlib import Path

import polars as pl
import typer

from epispectra.alphagenome.batch import precompute_batch
from epispectra.alphagenome.client import AlphaGenomeClient
from epispectra.util.logging import append_run_log, get_logger
from epispectra.util.seeds import SEED, set_global_seed

_LOG = get_logger("precompute_alphagenome")
app = typer.Typer(no_args_is_help=True)


@app.command()
def precompute(
    universe: Path = typer.Option(
        Path("epispectra_data/interim/parquet/variants/universe.parquet"),
        "--universe",
    ),
    tissues: str = typer.Option(
        "cortex,IMR-90,LCL", "--tissues",
        help="Comma-separated EpiSpectra tissue labels (must each be in configs/tissue_ontology.yaml).",
    ),
    n_workers: int = typer.Option(2, "--n-workers", help="ThreadPool size; keep small for rate limits."),
    model_version: str = typer.Option("alphagenome-1.0.2", "--model-version"),
    sleep_between_s: float = typer.Option(
        0.0, "--sleep-between-s",
        help="Optional per-call throttle in seconds. Set > 0 if you hit 429s.",
    ),
    report_path: Path = typer.Option(
        Path("intfiles/phase_1_ag_batch_log.tsv"), "--report-path",
        help="Where to write the per-call status report.",
    ),
) -> None:
    """Run the AG precompute batch."""
    set_global_seed(SEED)

    if not os.environ.get("ALPHAGENOME_API_KEY"):
        raise typer.BadParameter(
            "ALPHAGENOME_API_KEY env var is not set. "
            "Obtain a key from https://deepmind.google.com/science/alphagenome ."
        )

    df = pl.read_parquet(universe)
    _LOG.info("Variant universe: %d rows from %s", df.height, universe)

    tissue_tuple = tuple(t.strip() for t in tissues.split(",") if t.strip())
    _LOG.info("Tissues: %s", tissue_tuple)

    client = AlphaGenomeClient(model_version=model_version)

    progress = precompute_batch(
        df, tissue_tuple, client,
        n_workers=n_workers,
        sleep_between_s=sleep_between_s,
    )

    # Write a TSV report so the user can audit cache/computed/failed counts.
    report_path.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        {"variant_id": p.variant_id, "tissue": p.tissue, "status": p.status,
         "elapsed_s": p.elapsed_s, "error": p.error or ""}
        for p in progress
    ]
    pl.DataFrame(rows).write_csv(report_path, separator="\t")
    _LOG.info("Per-call report → %s", report_path)

    append_run_log({
        "phase": "M1",
        "step": "precompute_alphagenome",
        "model_version": model_version,
        "tissues": list(tissue_tuple),
        "n_variants": df.height,
        "n_pairs": df.height * len(tissue_tuple),
        "n_cached": sum(1 for p in progress if p.status == "cached"),
        "n_computed": sum(1 for p in progress if p.status == "computed"),
        "n_failed": sum(1 for p in progress if p.status == "failed"),
        "report_path": str(report_path),
    })


if __name__ == "__main__":
    app()
