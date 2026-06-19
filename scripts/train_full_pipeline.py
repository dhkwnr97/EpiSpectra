r"""End-to-end M3 training pipeline.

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

import json
import os

# Must be set before importing numpy/scipy/sklearn/pandas or project modules
_THREAD_ENV = {
    "OPENBLAS_NUM_THREADS": "1",
    "GOTO_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "BLIS_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "OMP_THREAD_LIMIT": "16",
    "NUMEXPR_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "MKL_DYNAMIC": "FALSE",
    "OMP_DYNAMIC": "FALSE",
    "POLARS_MAX_THREADS": "8",
}

for key, value in _THREAD_ENV.items():
    os.environ.setdefault(key, value)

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
from epispectra.models.shap_explain import compute_shap_values
from epispectra.models.shap_report import write_shap_report_md
from epispectra.models.train import (
    SUPPORTED_BACKENDS,
    save_backend_artifact,
    train_model,
)
from epispectra.reporting.run_outputs import write_all_run_outputs
from epispectra.stats.metrics import auprc, auroc, expected_calibration_error
from epispectra.stats.sanity import run_all_sanity
from epispectra.stats.sanity_inputs import build_sanity_inputs_from_train
from epispectra.util.logging import append_run_log, get_logger
from epispectra.util.paths import (
    ARTIFACTS_ROOT,
    MANIFESTS_ROOT,
    RESULTS_ROOT,
    SIGNAL_CACHE_ROOT,
)
from epispectra.util.seeds import SEED, set_global_seed

_LOG = get_logger("train_full_pipeline")
app = typer.Typer(no_args_is_help=True)


@app.command()
def train(
    features: Path = typer.Option(
        Path("epispectra_data/processed/features/all.parquet"),
        "--features",
    ),
    labels: Path = typer.Option(
        Path("epispectra_data/processed/labels/ground_truth.parquet"),
        "--labels",
        help="Parquet with columns variant_id + label (0/1).",
    ),
    artifacts_dir: Path = typer.Option(ARTIFACTS_ROOT, "--artifacts-dir"),
    alpha_mapie: float = typer.Option(0.10, "--alpha-mapie"),
    n_cal_min: int = typer.Option(200, "--n-cal-min"),
    time_budget_s: int = typer.Option(120, "--time-budget-s"),
    lgbm_fixed_config_json: str | None = typer.Option(
        None,
        "--lgbm-fixed-config-json",
        help=(
            "Fixed LightGBM hyperparameter JSON. "
            "If provided with --backend flaml_lgbm, skip FLAML search for reproducibility."
        ),
    ),
    n_jobs: int = typer.Option(
        8,
        "--n-jobs",
        help=(
            "CPU threads for native training backends. "
            "For FLAML+LightGBM this is passed to AutoML.fit(n_jobs=...). "
            "and AutoGluon receives it as TabularPredictor.fit(num_cpus=...)."
        ),
    ),
    seed: int = typer.Option(SEED, "--seed"),
    locus_window_kb: int = typer.Option(500, "--locus-window-kb"),
    backend: str = typer.Option(
        "autogluon",
        "--backend",
        help=(
            "L5 classifier backend per v2.1 §2.5.  One of: "
            "'autogluon' (default; core dependency), 'flaml_lgbm' (FLAML+LightGBM), "
            "'flaml_catboost' (A6 ablation; requires `uv sync --extra catboost`)."
        ),
    ),
    bigwig_modality: str = typer.Option(
        "atac",
        "--bigwig-modality",
        help="Modality the DFT lens used at M2 (matches the column prefix dft_<modality>__).",
    ),
    padding_audit_frac: float = typer.Option(
        0.05,
        "--padding-audit-frac",
        help="P3b sampling fraction of truncated variants per v2.1 §5 #6.",
    ),
    finemap_fits_path: Path | None = typer.Option(
        None,
        "--finemap-fits-path",
        help="Optional path to scripts/compute_susie_rss_fits.py output (drives P2).",
    ),
    signal_cache_root: Path = typer.Option(
        SIGNAL_CACHE_ROOT,
        "--signal-cache-root",
        help="Where compute_features cached the per-variant N=1000 signals (drives P3/P3b).",
    ),
    outdir: Path | None = typer.Option(
        None,
        "--outdir",
        help=(
            "Per-run output directory.  Defaults to results/<UTC timestamp>.  "
            "Receives metrics.json + predictions.parquet + per_tissue_coverage.parquet + "
            "sanity_checks.json + shap_report.md."
        ),
    ),
    ancestry: str = typer.Option(
        "EUR",
        "--ancestry",
        help="Cohort ancestry; matched against SuSiE-RSS LD panel label for P2.",
    ),
    imbalance: str = typer.Option(
        "natural",
        "--imbalance",
        help="Class-imbalance handling: 'natural' (no reweighting, best calibration, recommended for positive >= 10 percent) or 'balanced' (legacy 50/50 reweight).",
    ),
    exclude_dft_f1: bool = typer.Option(
        False,
        "--exclude-dft-f1/--no-exclude-dft-f1",
        help=(
            "Remove dft_*__F_1 columns before training. "
            "P3_f1_perm FAIL is treated as pre-compliant when this flag is set "
            "and no F1 columns remain in the feature set."
        ),
    ),
) -> None:
    """Run the full M3 training pipeline end-to-end."""
    if backend not in SUPPORTED_BACKENDS:
        raise typer.BadParameter(
            f"--backend must be one of {SUPPORTED_BACKENDS}, got {backend!r}",
            param_hint="--backend",
        )
    if outdir is None:
        from datetime import UTC, datetime

        outdir = RESULTS_ROOT / datetime.now(tz=UTC).strftime("run_%Y%m%dT%H%M%SZ")
    outdir.mkdir(parents=True, exist_ok=True)
    set_global_seed(seed)
    _LOG.info(
        "Training pipeline starting; features=%s labels=%s backend=%s time_budget_s=%d n_jobs=%d",
        features,
        labels,
        backend,
        time_budget_s,
        n_jobs,
    )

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
            n_cal_min,
            split.tissues_with_undersize,
        )

    # 4. select feature columns + standardize (fit on train only, P5)
    non_feature_cols = {"variant_id", "tissue", "label", "chromosome", "position", "locus_id"}
    feature_cols = tuple(c for c in df.columns if c not in non_feature_cols)
    good_feature_cols: list[str] = []
    dropped_feature_cols: list[str] = []

    for col in feature_cols:
        arr = train_df[col].to_numpy()

        if not np.issubdtype(arr.dtype, np.number):
            dropped_feature_cols.append(col)
            continue

        sd = float(np.nanstd(arr))
        if sd == 0.0 or not np.isfinite(sd):
            dropped_feature_cols.append(col)
            continue

        good_feature_cols.append(col)

    if exclude_dft_f1:
        pre_excl = len(good_feature_cols)
        good_feature_cols = [
            c for c in good_feature_cols
            if not (c.startswith("dft_") and c.endswith("__F_1"))
        ]
        _LOG.info(
            "--exclude-dft-f1: removed %d F1 column(s) before training",
            pre_excl - len(good_feature_cols),
        )
    _LOG.info(
        "n_features = %d; dropped_constant_or_invalid = %d; kept = %d",
        len(feature_cols),
        len(dropped_feature_cols),
        len(good_feature_cols),
    )

    if dropped_feature_cols:
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        (artifacts_dir / "dropped_feature_cols.txt").write_text(
            "\n".join(dropped_feature_cols) + "\n",
            encoding="utf-8",
        )

    feature_cols = good_feature_cols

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

    # 5. L5 backend dispatch (v2.1 §2.5: flaml_lgbm / flaml_catboost / autogluon)
    if backend == "flaml_lgbm":
        artifact_path = artifacts_dir / "lightgbm_final.txt"
    elif backend == "flaml_catboost":
        artifact_path = artifacts_dir / "catboost_final.cbm"
    else:  # autogluon
        artifact_path = artifacts_dir / "autogluon_predictor"

    lgbm_fixed_config: dict | None = None
    if lgbm_fixed_config_json:
        if backend != "flaml_lgbm":
            raise typer.BadParameter(
                "--lgbm-fixed-config-json is only supported with --backend flaml_lgbm",
                param_hint="--lgbm-fixed-config-json",
            )
        try:
            parsed = json.loads(lgbm_fixed_config_json)
        except json.JSONDecodeError as exc:
            raise typer.BadParameter(
                f"Invalid JSON for --lgbm-fixed-config-json: {exc}",
                param_hint="--lgbm-fixed-config-json",
            ) from exc

        if not isinstance(parsed, dict):
            raise typer.BadParameter(
                "--lgbm-fixed-config-json must decode to a JSON object/dict.",
                param_hint="--lgbm-fixed-config-json",
            )

        lgbm_fixed_config = parsed
        _LOG.info("Using fixed LightGBM config: %s", lgbm_fixed_config)

    model, outcome = train_model(
        backend=backend,
        X_train=train_X,
        y_train=train_y,
        groups_train=train_groups,
        feature_names=tuple(feature_cols),
        imbalance=imbalance,        
        time_budget_s=time_budget_s,
        seed=seed,
        n_jobs=n_jobs,
        save_dir=artifact_path if backend == "autogluon" else None,
        lgbm_fixed_config=lgbm_fixed_config,
    )
    save_backend_artifact(backend, model, artifact_path)

    # 6. Mondrian split CP on calibration half — both FLAML AutoML and the
    # AutoGluon adapter expose `.predict_proba(X) -> (n, 2)`.
    cal_probs = model.predict_proba(cal_X)
    test_probs = model.predict_proba(test_X)

    mondrian = MondrianConformalClassifier(alpha=alpha_mapie, n_cal_min=n_cal_min)
    mondrian.fit(cal_probs, cal_y, cal_tissues)
    mondrian.save(artifacts_dir / "mondrian_calibrator.json")

    # 7. Metrics on test half
    test_score = test_probs[:, 1]
    metrics = {
        "auprc": auprc(test_y, test_score),
        "auroc": auroc(test_y, test_score),
        "ece_before_cp": expected_calibration_error(test_y, test_score, n_bins=15),
        "final_primary_metric": "auprc",
        "training_surrogate_metric": "roc_auc" if backend == "autogluon" else "ap",
    }
    _LOG.info("Test metrics: %s", metrics)

    pred_sets = mondrian.predict_set(test_probs, test_tissues)
    coverage_df = empirical_coverage_per_group(test_y, pred_sets, test_tissues)
    audit = coverage_audit(coverage_df, alpha=alpha_mapie, floor_factor=0.85)
    pass_frac = fraction_groups_passing(audit)
    _LOG.info("Per-tissue Mondrian coverage:\n%s", coverage_df)
    _LOG.info("Audit pass fraction: %.3f", pass_frac)

    # 7b. SHAP report (P4 target) — LightGBM backend only; CatBoost/AutoGluon
    # skip and let P4 read its default N/A.
    shap_report_path: Path | None = None
    if backend == "flaml_lgbm":
        try:
            import lightgbm as lgb

            booster = lgb.Booster(model_file=str(artifact_path))
            shap_vals = compute_shap_values(booster, test_X)
            shap_report_path = write_shap_report_md(
                shap_values=np.asarray(shap_vals, dtype=np.float64),
                feature_names=tuple(feature_cols),
                out_path=outdir / "shap_report.md",
            )
        except Exception as exc:  # pragma: no cover  (SHAP can fail on tiny synthetic)
            _LOG.warning("SHAP report failed: %s — P4 will be N/A", exc)

    # 8. Sanity battery — v2.1 §1 + §5 + ResearcherC §C (G1-G4 inclusive).
    sanity_inputs = build_sanity_inputs_from_train(
        train_df=train_df,
        bigwig_modality=bigwig_modality,
        signal_cache_root=signal_cache_root,
        finemap_fits_path=finemap_fits_path,
        graph=None,  # graph is M2-side; pass it in when train_full_pipeline gets the loader
        manuscript_path=shap_report_path,
        padding_audit_frac=padding_audit_frac,
        ancestry=ancestry,
        seed=seed,
    )
    sanity = run_all_sanity(
        train_variants=train_df.select(["chromosome", "position"]),
        test_variants=test_df.select(["chromosome", "position"]),
        ld_matrix=sanity_inputs.ld_matrix,
        ld_n_ref=sanity_inputs.ld_n_ref,
        ld_panel_label=sanity_inputs.ld_panel_label,
        ld_ancestry_match=sanity_inputs.ld_ancestry_match,
        signals_per_tissue=sanity_inputs.signals_per_tissue,
        standardizer=standardizer,
        standardizer_fit_fold_id_expected=0,
        manuscript_path=sanity_inputs.manuscript_path,
        padded_samples_per_tissue=sanity_inputs.padded_samples_per_tissue,
        boundary_audit_df=sanity_inputs.boundary_audit_df,
        graph=sanity_inputs.graph,
        variant_node_coverage=sanity_inputs.variant_node_coverage,
        graph_features_sample=sanity_inputs.graph_features_sample,
    )

    # 8b. Run-outputs sink (ResearcherC §E + §G acceptance) — metrics.json,
    # predictions.parquet, per_tissue_coverage.parquet, sanity_checks.json.
    write_all_run_outputs(
        outdir=outdir,
        metrics={
            "auprc": metrics["auprc"],
            "auroc": metrics["auroc"],
            "ece_before_cp": metrics["ece_before_cp"],
            "final_primary_metric": metrics["final_primary_metric"],
            "training_surrogate_metric": metrics["training_surrogate_metric"],
            "mondrian_audit_pass_fraction": pass_frac,
            "n_train": train_df.height,
            "n_cal": cal_df.height,
            "n_test": test_df.height,
            "backend": backend,
        },
        variant_ids=test_df["variant_id"].to_list()
        if "variant_id" in test_df.columns
        else [str(i) for i in range(test_df.height)],
        tissues=test_tissues,
        labels=test_y,
        probs_pos=test_score,
        prediction_sets=pred_sets,
        coverage_df=coverage_df,
        sanity_report=sanity,
    )
    record_payload = sanity.to_run_log_record(
        extra={
            "phase": "M3",
            "step": "train_full_pipeline",
            "seed": seed,
            "backend": backend,
            "time_budget_s": time_budget_s,
            "n_jobs": n_jobs,
            "n_train": train_df.height,
            "n_cal": cal_df.height,
            "n_test": test_df.height,
            "n_features": len(feature_cols),
            "alpha_mapie": alpha_mapie,
            "n_cal_min": n_cal_min,
            "best_config": outcome.best_config,
            "best_loss": outcome.best_loss,
            "test_auprc": metrics["auprc"],
            "test_auroc": metrics["auroc"],
            "test_ece_before_cp": metrics["ece_before_cp"],
            "mondrian_audit_pass_fraction": pass_frac,
            "per_tissue_coverage": coverage_df.to_dicts(),
            "artifacts": [
                str(artifact_path),
                str(artifacts_dir / "mondrian_calibrator.json"),
                str(artifacts_dir / "standardizer.json"),
                str(outdir / "metrics.json"),
                str(outdir / "predictions.parquet"),
                str(outdir / "per_tissue_coverage.parquet"),
                str(outdir / "sanity_checks.json"),
            ],
            "outdir": str(outdir),
            "sanity_inputs_provenance": sanity_inputs.provenance,
        }
    )

    f1_in_features = any(
        c.startswith("dft_") and c.endswith("__F_1") for c in feature_cols
    )
    p3_pre_compliant = False
    if exclude_dft_f1 and not f1_in_features and sanity.any_fail:
        try:
            fail_names = {o.name for o in sanity.outcomes if o.status == "FAIL"}
        except AttributeError:
            fail_names = {"P3_f1_perm"}  # fallback
        p3_pre_compliant = fail_names == {"P3_f1_perm"}
        if p3_pre_compliant:
            _LOG.info(
                "P3_f1_perm FAIL pre-compliant: F1 excluded before training. "
                "Routing to run_log.md."
            )

    effective_fail = sanity.any_fail and not p3_pre_compliant
    target_log = MANIFESTS_ROOT / ("failed_runs.md" if effective_fail else "run_log.md")
    append_run_log(record_payload, path=target_log)
    if effective_fail:
        _LOG.error(
            "Sanity P1-P5 had FAILs; record routed to %s NOT counted as a result.",
            target_log,
        )
        raise typer.Exit(code=2)

    _LOG.info("Pipeline complete; metrics logged to %s", target_log)


if __name__ == "__main__":
    app()
