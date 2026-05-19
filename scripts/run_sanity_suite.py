"""Run the P1-P5 sanity suite standalone.

Useful for debugging without running the full training pipeline. Pulls inputs
from the same artifact locations as `train_full_pipeline.py`.

Run:
    uv run python scripts/run_sanity_suite.py \\
        --train-variants epispectra_data/processed/features/all.parquet \\
        --test-variants  epispectra_data/processed/features/test.parquet
"""

from __future__ import annotations

from pathlib import Path

import polars as pl
import typer

from epispectra.stats.sanity import run_all_sanity
from epispectra.util.logging import append_run_log, get_logger
from epispectra.util.paths import MANIFESTS_ROOT

_LOG = get_logger("run_sanity_suite")
app = typer.Typer(no_args_is_help=True)


@app.command()
def run(
    train_variants: Path = typer.Option(..., "--train-variants"),
    test_variants: Path = typer.Option(..., "--test-variants"),
    manuscript: Path | None = typer.Option(None, "--manuscript"),
    standardizer_json: Path | None = typer.Option(None, "--standardizer-json"),
) -> None:
    """Run P1-P5 on already-split train/test variant parquets + optional aux files."""
    train_df = pl.read_parquet(train_variants).select(["chromosome", "position"])
    test_df = pl.read_parquet(test_variants).select(["chromosome", "position"])

    standardizer = None
    if standardizer_json is not None and standardizer_json.exists():
        from epispectra.features.standardize import PerModalityStandardizer  # noqa: PLC0415

        standardizer = PerModalityStandardizer.load(standardizer_json)

    report = run_all_sanity(
        train_variants=train_df,
        test_variants=test_df,
        standardizer=standardizer,
        manuscript_path=manuscript,
    )

    _LOG.info("Sanity outcomes:")
    for o in report.outcomes:
        _LOG.info("  %s = %s | %s", o.name, o.status, o.details)

    target = MANIFESTS_ROOT / ("failed_runs.md" if report.any_fail else "run_log.md")
    append_run_log(report.to_run_log_record(extra={"step": "run_sanity_suite"}), path=target)

    if report.any_fail:
        _LOG.error("Sanity FAIL — see %s", target)
        raise typer.Exit(code=2)
    _LOG.info("Sanity PASS — logged to %s", target)


if __name__ == "__main__":
    app()
