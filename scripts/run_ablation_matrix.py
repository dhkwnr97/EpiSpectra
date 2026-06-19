"""Run the full A0..A5 ablation matrix and write the M4 report.

Reads the M2 feature parquet + labels parquet (same inputs as `train_full_pipeline.py`),
assigns locus_id, applies chromosome holdout, then for each ablation config runs
5-fold GroupKFold CV on the TRAINING side (chr1-7, 9-21).

Output:
- `intfiles/phase_5_ablation_report.md` — markdown report (overwritten each run).
- One YAML block per ablation appended to `manifests/run_log.md`.

Run:
    uv run python scripts/run_ablation_matrix.py \\
        --features epispectra_data/processed/features/all.parquet \\
        --labels   epispectra_data/processed/labels/ground_truth.parquet \\
        --time-budget-s 120 \\
        --skip-tabpfn-if-missing
"""

from __future__ import annotations

from pathlib import Path

import polars as pl
import typer

from epispectra.ablation.compare import build_contrast_table
from epispectra.ablation.matrix import ABLATIONS
from epispectra.ablation.report import write_ablation_report
from epispectra.ablation.runner import run_full_matrix
from epispectra.cv.holdout import (
    assert_no_chromosome_leak,
    chromosome_holdout,
)
from epispectra.cv.locus_grouping import assign_locus_id
from epispectra.util.logging import append_run_log, get_logger
from epispectra.util.seeds import SEED, set_global_seed

_LOG = get_logger("run_ablation_matrix")
app = typer.Typer(no_args_is_help=True)


@app.command()
def run(
    features: Path = typer.Option(
        Path("epispectra_data/processed/features/all.parquet"),
        "--features",
    ),
    labels: Path = typer.Option(
        Path("epispectra_data/processed/labels/ground_truth.parquet"),
        "--labels",
    ),
    out_report: Path = typer.Option(
        Path("intfiles/phase_5_ablation_report.md"),
        "--out-report",
    ),
    time_budget_s: int = typer.Option(120, "--time-budget-s"),
    alpha_mapie: float = typer.Option(0.10, "--alpha-mapie"),
    n_cal_min: int = typer.Option(200, "--n-cal-min"),
    n_boot: int = typer.Option(2000, "--n-boot"),
    seed: int = typer.Option(SEED, "--seed"),
    locus_window_kb: int = typer.Option(500, "--locus-window-kb"),
    skip_tabpfn_if_missing: bool = typer.Option(
        True,
        "--skip-tabpfn-if-missing/--require-tabpfn",
        help="If tabpfn is not installed, run only A0..A4 instead of failing.",
    ),
) -> None:
    """Run the M4 ablation matrix end-to-end."""
    set_global_seed(seed)
    _LOG.info(
        "M4 ablation matrix: features=%s labels=%s seed=%d time_budget=%ds",
        features,
        labels,
        seed,
        time_budget_s,
    )

    feat = pl.read_parquet(features)
    lab = pl.read_parquet(labels).select(["variant_id", "label"])
    df = feat.join(lab, on="variant_id", how="inner")
    _LOG.info("Joined features+labels: %d rows × %d cols", df.height, len(df.columns))

    df = assign_locus_id(df, window_kb=locus_window_kb)
    train_df, holdout_df = chromosome_holdout(df)
    assert_no_chromosome_leak(train_df, holdout_df)
    _LOG.info(
        "After chromosome holdout: train=%d, holdout=%d",
        train_df.height,
        holdout_df.height,
    )

    configs = dict(ABLATIONS)
    if skip_tabpfn_if_missing:
        try:
            import tabpfn  # noqa: F401
        except ImportError:
            _LOG.warning(
                "tabpfn not installed; dropping A5 from this run (caveat: A5 will not appear in the report)."
            )
            configs.pop("A5", None)

    results = run_full_matrix(
        configs,
        train_df,
        n_splits=5,
        time_budget_s=time_budget_s,
        seed=seed,
        alpha_mapie=alpha_mapie,
        n_cal_min=n_cal_min,
    )

    contrast_df = build_contrast_table(results, n_boot=n_boot, seed=seed)
    write_ablation_report(
        results,
        contrast_df,
        out_path=out_report,
        n_boot=n_boot,
        seed=seed,
        dataset_label=str(features),
    )
    _LOG.info("Wrote M4 report → %s", out_report)

    # Per-config run-log entries
    for cid, res in results.items():
        append_run_log(
            {
                "phase": "M4",
                "step": "run_ablation_matrix",
                "config_id": cid,
                "summary": res.summary_dict(),
                "n_train": train_df.height,
                "n_holdout": holdout_df.height,
                "seed": seed,
                "time_budget_s": time_budget_s,
                "alpha_mapie": alpha_mapie,
                "n_cal_min": n_cal_min,
            }
        )

    # Top-level contrast summary
    append_run_log(
        {
            "phase": "M4",
            "step": "ablation_contrasts",
            "n_boot": n_boot,
            "seed": seed,
            "contrasts": contrast_df.to_dicts(),
            "report_path": str(out_report),
        }
    )


if __name__ == "__main__":
    app()
