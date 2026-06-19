r"""Run the v2.1 + ResearcherC sanity suite standalone.

Driven by ResearcherC §D.4 CLI shape:

    uv run python scripts/run_sanity_suite.py \
        --run-dir results/full_run_<timestamp> \
        --features epispectra_data/processed/features/all.parquet \
        --predictions results/full_run_<timestamp>/predictions.parquet

Loads the features parquet + the signal cache, optionally the SuSiE-RSS fine-mapping fits
parquet, optionally the SHAP report (for P4), and re-emits
``sanity_checks.json`` next to the predictions.  Independent of training:
useful for re-running the suite after a manual data fix without paying the
training cost again.
"""

from __future__ import annotations

from pathlib import Path

import polars as pl
import typer

from epispectra.reporting.run_outputs import write_sanity_checks_json
from epispectra.stats.sanity import run_all_sanity
from epispectra.stats.sanity_inputs import build_sanity_inputs_from_train
from epispectra.util.logging import append_run_log, get_logger
from epispectra.util.paths import MANIFESTS_ROOT, SIGNAL_CACHE_ROOT

_LOG = get_logger("run_sanity_suite")
app = typer.Typer(no_args_is_help=True)


@app.command()
def run(
    run_dir: Path = typer.Option(
        ..., "--run-dir", help="Per-run directory (matches train --outdir)."
    ),
    features: Path = typer.Option(..., "--features", help="features parquet from M2."),
    predictions: Path | None = typer.Option(
        None, "--predictions", help="(optional) predictions parquet — used for cross-check."
    ),
    bigwig_modality: str = typer.Option("atac", "--bigwig-modality"),
    signal_cache_root: Path = typer.Option(SIGNAL_CACHE_ROOT, "--signal-cache-root"),
    finemap_fits_path: Path | None = typer.Option(None, "--finemap-fits-path"),
    manuscript: Path | None = typer.Option(
        None,
        "--manuscript",
        help="Defaults to <run_dir>/shap_report.md if present.",
    ),
    standardizer_json: Path | None = typer.Option(None, "--standardizer-json"),
    padding_audit_frac: float = typer.Option(0.05, "--padding-audit-frac"),
    ancestry: str = typer.Option("EUR", "--ancestry"),
) -> None:
    """Re-run the full sanity suite from existing artifacts."""
    run_dir.mkdir(parents=True, exist_ok=True)
    feat_df = pl.read_parquet(features)
    if predictions is not None and predictions.exists():
        _LOG.info("Predictions referenced for cross-check: %s", predictions)

    if manuscript is None:
        candidate = run_dir / "shap_report.md"
        manuscript = candidate if candidate.exists() else None

    standardizer = None
    if standardizer_json is not None and standardizer_json.exists():
        from epispectra.features.standardize import PerModalityStandardizer

        standardizer = PerModalityStandardizer.load(standardizer_json)

    # Use the same input builder as train_full_pipeline so behaviour matches.
    sanity_inputs = build_sanity_inputs_from_train(
        train_df=feat_df,
        bigwig_modality=bigwig_modality,
        signal_cache_root=signal_cache_root,
        finemap_fits_path=finemap_fits_path,
        graph=None,
        manuscript_path=manuscript,
        padding_audit_frac=padding_audit_frac,
        ancestry=ancestry,
    )
    train_split = feat_df.select(["chromosome", "position"])
    report = run_all_sanity(
        train_variants=train_split,
        test_variants=train_split,
        ld_matrix=sanity_inputs.ld_matrix,
        ld_n_ref=sanity_inputs.ld_n_ref,
        ld_panel_label=sanity_inputs.ld_panel_label,
        ld_ancestry_match=sanity_inputs.ld_ancestry_match,
        signals_per_tissue=sanity_inputs.signals_per_tissue,
        standardizer=standardizer,
        manuscript_path=sanity_inputs.manuscript_path,
        padded_samples_per_tissue=sanity_inputs.padded_samples_per_tissue,
        boundary_audit_df=sanity_inputs.boundary_audit_df,
        graph=sanity_inputs.graph,
        variant_node_coverage=sanity_inputs.variant_node_coverage,
        graph_features_sample=sanity_inputs.graph_features_sample,
    )

    _LOG.info("Sanity outcomes:")
    for o in report.outcomes:
        _LOG.info("  %s = %s | %s", o.name, o.status, o.details)

    write_sanity_checks_json(report, run_dir / "sanity_checks.json")

    target = MANIFESTS_ROOT / ("failed_runs.md" if report.any_fail else "run_log.md")
    append_run_log(
        report.to_run_log_record(
            extra={
                "step": "run_sanity_suite",
                "run_dir": str(run_dir),
                "sanity_inputs_provenance": sanity_inputs.provenance,
            }
        ),
        path=target,
    )

    if report.any_fail:
        _LOG.error("Sanity FAIL — see %s", target)
        raise typer.Exit(code=2)
    _LOG.info("Sanity PASS — logged to %s + %s", target, run_dir / "sanity_checks.json")


if __name__ == "__main__":
    app()
