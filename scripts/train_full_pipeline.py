"""End-to-end M3 training pipeline.

Reads `epispectra_data/processed/features/all.parquet` (from M2's
`compute_features_for_all_variants.py`) plus a labels parquet, then:

1. Assigns `locus_id` via Union-Find on ±500 kb overlap.
2. Holds out chr8 + chr22.
3. Splits the holdout 50/50 by tissue → calibration + test.
4. Fits the per-modality standardizer on TRAINING ONLY (P5).
5. Trains LightGBM via FLAML with GroupKFold (`locus_id`) internal CV.
6. Calibrates Mondrian split CP on the calibration half.
7. Evaluates AUPRC, AUROC, ECE, per-tissue Mondrian coverage on the test half.
8. Runs the P1-P5 sanity suite; if any check FAILS, the run is logged to
   `manifests/failed_runs.md` (NOT `run_log.md`) per `docs/v2_04 §5`.
9. Saves artifacts: lightgbm_final.txt, mapie_calibrator.pkl, standardizer.json.

Run:
    uv run python scripts/train_full_pipeline.py \\
        --features epispectra_data/processed/features/all.parquet \\
        --labels   epispectra_data/processed/labels/ground_truth.parquet
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import typer

from epispectra.conformal.coverage import (
    coverage_audit,
    empirical_coverage_per_group,
    fraction_groups_passing,
)
from epispectra.conformal.mondrian import MondrianConformalClassifier
from epispectra.cv.holdout import (
    assert_no_chromosome_leak,
    chromosome_holdout,
    split_holdout_for_calibration,
)
from epispectra.cv.locus_grouping import assign_locus_id
from epispectra.features.standardize import PerModalityStandardizer
from epispectra.models.lightgbm_train import save_lightgbm_native, train_with_flaml
from epispectra.stats.metrics import auprc, auroc, expected_calibration_error
from epispectra.stats.sanity import run_all_sanity
from epispectra.util.logging import append_run_log, get_logger
from epispectra.util.paths import ARTIFACTS_ROOT, MANIFESTS_ROOT
from epispectra.util.seeds import SEED, set_global_seed

_LOG = get_logger("train_full_pipeline")
app = typer.Typer(no_args_is_help=True)


@app.command()
def train(
    features: Path = typer.Option(
        Path("epispectra_data/processed/features/all.parquet"), "--features",
    ),
    labels: Path = typer.Option(
        Path("epispectra_data/processed/labels/ground_truth.parquet"), "--labels",
        help="Parquet with columns variant_id + label (0/1).",
    ),
    artifacts_dir: Path = typer.Option(ARTIFACTS_ROOT, "--artifacts-dir"),
    alpha_mapie: float = typer.Option(0.10, "--alpha-mapie"),
    n_cal_min: int = typer.Option(200, "--n-cal-min"),
    time_budget_s: int = typer.Option(120, "--time-budget-s"),
    seed: int = typer.Option(SEED, "--seed"),
    locus_window_kb: int = typer.Option(500, "--locus-window-kb"),
) -> None:
    """Run the full M3 training pipeline end-to-end."""
    set_global_seed(seed)
    _LOG.info("Training pipeline starting; features=%s labels=%s", features, labels)

    # 0. Load + join features and labels
    feat = pl.read_parquet(features)
    lab = pl.read_parquet(labels).select(["variant_id", "label"])
    df = feat.join(lab, on="variant_id", how="inner")
    _LOG.info("Joined features+labels: %d rows", df.height)

    if "chromosome" not in df.columns or "position" not in df.columns:
        raise typer.BadParameter(
            "features parquet must contain `chromosome` and `position` columns "
            "(emitted by M1 build_variant_universe → features assembly carries them)."
        )

    # 1. locus_id
    df = assign_locus_id(df, window_kb=locus_window_kb)

    # 2. chromosome holdout
    train_df, holdout_df = chromosome_holdout(df)
    assert_no_chromosome_leak(train_df, holdout_df)

    # 3. calibration / test split inside holdout
    split = split_holdout_for_calibration(holdout_df, n_cal_min_per_group=n_cal_min, seed=seed)
    cal_df = split.calibration
    test_df = split.test
    if split.tissues_with_undersize:
        _LOG.warning(
            "Tissues with calibration size below %d: %s — consider expanding holdout to chr8+chr18+chr22 per D3.4",
            n_cal_min, split.tissues_with_undersize,
        )

    # 4. select feature columns + standardize (fit on train only, P5)
    non_feature_cols = {"variant_id", "tissue", "label", "chromosome", "position", "locus_id"}
    feature_cols = tuple(c for c in df.columns if c not in non_feature_cols)
    _LOG.info("n_features = %d", len(feature_cols))

    standardizer = PerModalityStandardizer()
    standardizer.fit(train_df.select(feature_cols), fold_id=0)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    standardizer.save(artifacts_dir / "standardizer.json")

    train_X = standardizer.transform(train_df.select(feature_cols)).to_numpy()
    cal_X = standardizer.transform(cal_df.select(feature_cols)).to_numpy()
    test_X = standardizer.transform(test_df.select(feature_cols)).to_numpy()

    train_y = train_df["label"].to_numpy().astype(np.int64)
    cal_y = cal_df["label"].to_numpy().astype(np.int64)
    test_y = test_df["label"].to_numpy().astype(np.int64)
    train_groups = train_df["locus_id"].to_numpy().astype(np.int64)
    cal_tissues = cal_df["tissue"].to_numpy()
    test_tissues = test_df["tissue"].to_numpy()

    # 5. FLAML + LightGBM
    automl, outcome = train_with_flaml(
        X_train=train_X, y_train=train_y, groups_train=train_groups,
        feature_names=feature_cols, time_budget_s=time_budget_s, seed=seed,
    )
    save_lightgbm_native(automl, artifacts_dir / "lightgbm_final.txt")

    # 6. Mondrian split CP on calibration half
    cal_probs = automl.predict_proba(cal_X)
    test_probs = automl.predict_proba(test_X)

    mondrian = MondrianConformalClassifier(alpha=alpha_mapie, n_cal_min=n_cal_min)
    mondrian.fit(cal_probs, cal_y, cal_tissues)
    mondrian.save(artifacts_dir / "mondrian_calibrator.json")

    # 7. Metrics on test half
    test_score = test_probs[:, 1]
    metrics = {
        "auprc": auprc(test_y, test_score),
        "auroc": auroc(test_y, test_score),
        "ece_before_cp": expected_calibration_error(test_y, test_score, n_bins=15),
    }
    _LOG.info("Test metrics: %s", metrics)

    pred_sets = mondrian.predict_set(test_probs, test_tissues)
    coverage_df = empirical_coverage_per_group(test_y, pred_sets, test_tissues)
    audit = coverage_audit(coverage_df, alpha=alpha_mapie, floor_factor=0.85)
    pass_frac = fraction_groups_passing(audit)
    _LOG.info("Per-tissue Mondrian coverage:\n%s", coverage_df)
    _LOG.info("Audit pass fraction: %.3f", pass_frac)

    # 8. P1-P5 sanity
    sanity = run_all_sanity(
        train_variants=train_df.select(["chromosome", "position"]),
        test_variants=test_df.select(["chromosome", "position"]),
        ld_matrix=None,            # supplied only when fSuSiE was used in feature-build
        ld_n_ref=None,
        signals_per_tissue=None,   # supplied only when DFT permutation is run separately
        standardizer=standardizer,
        standardizer_fit_fold_id_expected=0,
    )
    record_payload = sanity.to_run_log_record(extra={
        "phase": "M3",
        "step": "train_full_pipeline",
        "seed": seed,
        "n_train": train_df.height,
        "n_cal": cal_df.height,
        "n_test": test_df.height,
        "n_features": len(feature_cols),
        "alpha_mapie": alpha_mapie,
        "n_cal_min": n_cal_min,
        "flaml_best_config": outcome.best_config,
        "flaml_best_loss": outcome.best_loss,
        "test_auprc": metrics["auprc"],
        "test_auroc": metrics["auroc"],
        "test_ece_before_cp": metrics["ece_before_cp"],
        "mondrian_audit_pass_fraction": pass_frac,
        "per_tissue_coverage": coverage_df.to_dicts(),
        "artifacts": [
            str(artifacts_dir / "lightgbm_final.txt"),
            str(artifacts_dir / "mondrian_calibrator.json"),
            str(artifacts_dir / "standardizer.json"),
        ],
    })

    target_log = MANIFESTS_ROOT / ("failed_runs.md" if sanity.any_fail else "run_log.md")
    append_run_log(record_payload, path=target_log)
    if sanity.any_fail:
        _LOG.error(
            "Sanity P1-P5 had FAILs; record routed to %s NOT counted as a result.",
            target_log,
        )
        raise typer.Exit(code=2)

    _LOG.info("Pipeline complete; metrics logged to %s", target_log)


if __name__ == "__main__":
    app()
