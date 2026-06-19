r"""Render the per-run markdown report from artifacts (ResearcherC §D.5).

Usage:

    uv run python scripts/generate_run_report.py \
        --run-dir results/full_run_<timestamp> \
        --out reports/latest_run_summary.md

Reads ``metrics.json``, ``sanity_checks.json``, ``per_tissue_coverage.parquet``
from the run directory and emits the six-section markdown.
"""

from __future__ import annotations

from pathlib import Path

import typer

from epispectra.reporting.markdown_report import render_run_report
from epispectra.util.logging import get_logger
from epispectra.util.paths import REPORTS_ROOT

_LOG = get_logger("generate_run_report")
app = typer.Typer(no_args_is_help=True)


@app.command()
def run(
    run_dir: Path = typer.Option(..., "--run-dir"),
    out: Path = typer.Option(REPORTS_ROOT / "latest_run_summary.md", "--out"),
    disease_context: str = typer.Option(
        "Alzheimer's disease",
        "--disease-context",
        help="Used in the biological interpretation section.",
    ),
) -> None:
    out_path = render_run_report(
        run_dir=run_dir,
        out_path=out,
        disease_context=disease_context,
    )
    _LOG.info("report written to %s", out_path)


if __name__ == "__main__":
    app()
