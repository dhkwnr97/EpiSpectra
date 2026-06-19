"""Per-config ablation runner + full-matrix orchestrator.

For each (config, fold), we:
1. Drop columns matching the config's `disabled_prefixes`.
2. Fit the standardizer on training only (P5 — fresh per fold).
3. Train the chosen classifier (lightgbm via FLAML, or tabpfn_wide).
4. Predict probabilities on the validation fold; record AUPRC, AUROC.
5. (If `apply_conformal`) fit Mondrian on a 50% slice of the val fold and
   compute coverage on the other 50%.

The "calibration inside the CV fold" pattern in step 5 differs from M3's
"calibration on the chr8+chr22 holdout" pattern. We use the in-fold split
here because the ablation matrix asks "does this lens contribute to AUPRC
across folds?", which is a CV-mean question that doesn't benefit from the
held-out chromosome split. The held-out coverage number remains the
manuscript-grade report — this is a CV-mean diagnostic.

§0.5: each per-fold AUPRC is computed via `epispectra.stats.metrics.auprc`,
which we cross-checked against sklearn in M3. No new math here.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from importlib import import_module
from typing import Any, Protocol

import numpy as np
import numpy.typing as npt
import polars as pl

from epispectra.ablation.configs import AblationConfig
from epispectra.conformal.coverage import (
    coverage_audit,
    empirical_coverage_per_group,
    fraction_groups_passing,
)
from epispectra.conformal.mondrian import MondrianConformalClassifier
from epispectra.cv.locus_grouping import group_kfold_splits
from epispectra.features.standardize import PerModalityStandardizer
from epispectra.models.train import train_model
from epispectra.stats.metrics import auprc, auroc, expected_calibration_error
from epispectra.util.logging import get_logger
from epispectra.util.seeds import SEED, set_global_seed

_LOG = get_logger(__name__)

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]


class _SupportsFitPredictProba(Protocol):
    """Minimal classifier surface our ablation runner needs."""

    def fit(self, X: FloatArray, y: IntArray) -> Any: ...
    def predict_proba(self, X: FloatArray) -> FloatArray: ...


@dataclass(frozen=True)
class FoldOutcome:
    """Diagnostics from a single ablation × fold."""

    fold: int
    auprc: float
    auroc: float
    ece_before_cp: float
    per_tissue_coverage_pass_fraction: float
    n_train: int
    n_val: int
    elapsed_s: float


@dataclass(frozen=True)
class AblationResult:
    """Per-config aggregate across the 5 folds."""

    config_id: str
    fold_outcomes: tuple[FoldOutcome, ...]
    error: str | None = None

    @property
    def n_folds(self) -> int:
        return len(self.fold_outcomes)

    @property
    def fold_auprc(self) -> FloatArray:
        return np.asarray([f.auprc for f in self.fold_outcomes], dtype=np.float64)

    @property
    def fold_auroc(self) -> FloatArray:
        return np.asarray([f.auroc for f in self.fold_outcomes], dtype=np.float64)

    @property
    def fold_coverage_pass(self) -> FloatArray:
        return np.asarray(
            [f.per_tissue_coverage_pass_fraction for f in self.fold_outcomes],
            dtype=np.float64,
        )

    def mean_auprc(self) -> float:
        return float(self.fold_auprc.mean())

    def summary_dict(self) -> dict[str, Any]:
        return {
            "config_id": self.config_id,
            "n_folds": self.n_folds,
            "mean_auprc": self.mean_auprc(),
            "fold_auprc": self.fold_auprc.tolist(),
            "fold_auroc": self.fold_auroc.tolist(),
            "fold_coverage_pass_fraction": self.fold_coverage_pass.tolist(),
            "error": self.error,
        }


def select_feature_columns(
    df: pl.DataFrame,
    disabled_prefixes: tuple[str, ...],
    non_feature_cols: frozenset[str] = frozenset(
        {
            "variant_id",
            "tissue",
            "label",
            "chromosome",
            "position",
            "locus_id",
        }
    ),
) -> tuple[str, ...]:
    """Return the column subset for a config, after applying lens masks.

    A column is included iff it is NOT in `non_feature_cols` AND does NOT
    start with any of `disabled_prefixes`.
    """
    keep: list[str] = []
    for col in df.columns:
        if col in non_feature_cols:
            continue
        if any(col.startswith(p) for p in disabled_prefixes):
            continue
        keep.append(col)
    return tuple(keep)


def _instantiate_classifier(
    config: AblationConfig,
    seed: int,
) -> _SupportsFitPredictProba | None:
    """Instantiate the classifier named by the config.

    Returns `None` if the classifier is unavailable (e.g. `tabpfn_wide`
    package not installed) — the caller logs a SKIP and the config is
    excluded from the report.
    """
    if config.classifier == "lightgbm":
        # We delegate to FLAML inside `_run_one_fold`; this branch is only
        # the marker that LightGBM is the target.
        return _LightGBMMarker()
    if config.classifier == "tabpfn_wide":
        try:
            tabpfn = import_module("tabpfn")
            TabPFNClassifier = tabpfn.TabPFNClassifier
        except (ImportError, AttributeError):
            _LOG.warning(
                "A5 (TabPFN-Wide) skipped: `tabpfn` not installed. "
                "Run `uv add tabpfn` to enable, or accept the manuscript caveat "
                "that A5 is not exercised."
            )
            return None
        # TabPFN-Wide is a sub-mode of TabPFN reachable via `device` / `N_ensemble_configurations`;
        # exact instantiation kept simple here — refine when user actually installs.
        return TabPFNClassifier(device="cpu", N_ensemble_configurations=32)  # type: ignore[call-arg]

    raise ValueError(f"Unknown classifier {config.classifier!r}")


class _LightGBMMarker:
    """Sentinel that the runner should call FLAML+LightGBM rather than a
    plug-in classifier. Implements the Protocol trivially (never called)."""

    def fit(self, X: FloatArray, y: IntArray) -> _LightGBMMarker:
        return self

    def predict_proba(self, X: FloatArray) -> FloatArray:
        raise RuntimeError("_LightGBMMarker.predict_proba should never be called")


def _run_one_fold(
    config: AblationConfig,
    fold_idx: int,
    train_idx: IntArray,
    val_idx: IntArray,
    df: pl.DataFrame,
    feature_cols: tuple[str, ...],
    label_col: str,
    tissue_col: str,
    locus_col: str,
    time_budget_s: int,
    seed: int,
    alpha_mapie: float,
    n_cal_min: int,
) -> FoldOutcome:
    """Train + evaluate one fold for one config."""
    t0 = time.time()
    set_global_seed(seed)

    train_df = df[list(int(i) for i in train_idx)]
    val_df = df[list(int(i) for i in val_idx)]

    # Standardize: fit on train ONLY (P5; we use a different fold_id per
    # iteration so an audit downstream can confirm the discipline)
    standardizer = PerModalityStandardizer()
    standardizer.fit(train_df.select(feature_cols), fold_id=fold_idx)

    X_train = standardizer.transform(train_df.select(feature_cols)).to_numpy()
    X_val = standardizer.transform(val_df.select(feature_cols)).to_numpy()
    y_train = train_df[label_col].to_numpy().astype(np.int64)
    y_val = val_df[label_col].to_numpy().astype(np.int64)
    groups_train = train_df[locus_col].to_numpy().astype(np.int64)
    tissues_val = val_df[tissue_col].to_numpy()

    # Train.  The L5 backends share a ``train_model`` dispatcher (v2.1 §2.5):
    # lightgbm -> flaml_lgbm (default), flaml_catboost (A6), autogluon (A7).
    # Non-backend classifiers (e.g. tabpfn_wide for A5) go through the
    # _instantiate_classifier fallback.
    _BACKEND_MAP = {
        "lightgbm": "flaml_lgbm",
        "flaml_lgbm": "flaml_lgbm",
        "flaml_catboost": "flaml_catboost",
        "autogluon": "autogluon",
    }
    if config.classifier in _BACKEND_MAP:
        backend = _BACKEND_MAP[config.classifier]
        model, _ = train_model(
            backend=backend,  # type: ignore[arg-type]
            X_train=X_train,
            y_train=y_train,
            groups_train=groups_train,
            feature_names=feature_cols,
            time_budget_s=time_budget_s,
            seed=seed,
        )
        val_probs = model.predict_proba(X_val)
    else:
        clf = _instantiate_classifier(config, seed=seed)
        if clf is None:
            raise RuntimeError(
                f"Classifier {config.classifier!r} unavailable; "
                "skip the config or install the package."
            )
        clf.fit(X_train, y_train)
        val_probs = clf.predict_proba(X_val)

    val_score = val_probs[:, 1]

    fold_auprc = auprc(y_val, val_score)
    fold_auroc = auroc(y_val, val_score)
    fold_ece = expected_calibration_error(y_val, val_score, n_bins=15)

    # Conformal coverage diagnostic (in-fold half/half split)
    coverage_pass_frac = float("nan")
    if config.apply_conformal:
        rng = np.random.default_rng(seed + fold_idx)
        perm = rng.permutation(val_idx.size)
        half = val_idx.size // 2
        cal_local = perm[:half]
        test_local = perm[half:]
        tissues_cal = tissues_val[cal_local]
        # Each tissue needs ≥ n_cal_min in cal; in CV folds we may have fewer.
        unique_t, counts = np.unique(tissues_cal, return_counts=True)
        if (counts < n_cal_min).any():
            _LOG.debug(
                "Fold %d: in-fold cal half has tissues with < %d samples (%s); "
                "skipping coverage check for those.",
                fold_idx,
                n_cal_min,
                dict(zip(unique_t, counts, strict=True)),
            )
            # Relax: only run on tissues with enough samples.
            keep_t = set(t for t, c in zip(unique_t, counts, strict=True) if c >= n_cal_min)
            if not keep_t:
                _LOG.debug(
                    "Fold %d: no tissue has ≥ %d cal samples; coverage check skipped.",
                    fold_idx,
                    n_cal_min,
                )
                coverage_pass_frac = float("nan")
            else:
                cal_mask = np.array([t in keep_t for t in tissues_cal])
                test_mask = np.array([t in keep_t for t in tissues_val[test_local]])
                if cal_mask.any() and test_mask.any():
                    mondrian = MondrianConformalClassifier(alpha=alpha_mapie, n_cal_min=n_cal_min)
                    mondrian.fit(
                        val_probs[cal_local][cal_mask],
                        y_val[cal_local][cal_mask],
                        tissues_cal[cal_mask],
                    )
                    pred_sets = mondrian.predict_set(
                        val_probs[test_local][test_mask],
                        tissues_val[test_local][test_mask],
                    )
                    cov_df = empirical_coverage_per_group(
                        y_val[test_local][test_mask],
                        pred_sets,
                        tissues_val[test_local][test_mask],
                    )
                    audit = coverage_audit(cov_df, alpha=alpha_mapie, floor_factor=0.85)
                    coverage_pass_frac = fraction_groups_passing(audit)
        else:
            mondrian = MondrianConformalClassifier(alpha=alpha_mapie, n_cal_min=n_cal_min)
            mondrian.fit(val_probs[cal_local], y_val[cal_local], tissues_cal)
            pred_sets = mondrian.predict_set(
                val_probs[test_local],
                tissues_val[test_local],
            )
            cov_df = empirical_coverage_per_group(
                y_val[test_local],
                pred_sets,
                tissues_val[test_local],
            )
            audit = coverage_audit(cov_df, alpha=alpha_mapie, floor_factor=0.85)
            coverage_pass_frac = fraction_groups_passing(audit)

    elapsed = time.time() - t0
    _LOG.info(
        "ablation %s fold=%d AUPRC=%.4f AUROC=%.4f ECE=%.4f cov_pass=%.3f (%.1fs)",
        config.id,
        fold_idx,
        fold_auprc,
        fold_auroc,
        fold_ece,
        coverage_pass_frac,
        elapsed,
    )
    return FoldOutcome(
        fold=fold_idx,
        auprc=fold_auprc,
        auroc=fold_auroc,
        ece_before_cp=fold_ece,
        per_tissue_coverage_pass_fraction=coverage_pass_frac,
        n_train=int(train_idx.size),
        n_val=int(val_idx.size),
        elapsed_s=elapsed,
    )


def run_ablation(
    config: AblationConfig,
    df: pl.DataFrame,
    *,
    label_col: str = "label",
    tissue_col: str = "tissue",
    locus_col: str = "locus_id",
    n_splits: int = 5,
    time_budget_s: int = 120,
    seed: int = SEED,
    alpha_mapie: float = 0.10,
    n_cal_min: int = 200,
) -> AblationResult:
    """Run one ablation configuration across 5 GroupKFold folds.

    The DataFrame `df` must already contain a `locus_id` column (call
    `cv.locus_grouping.assign_locus_id` before invoking). Chromosome holdout
    handling is the CALLER's responsibility — this function operates on
    whatever DataFrame is passed.
    """
    if locus_col not in df.columns:
        raise KeyError(f"df missing {locus_col!r}; call cv.locus_grouping.assign_locus_id first")

    feature_cols = select_feature_columns(df, config.disabled_prefixes)
    _LOG.info(
        "running ablation %s: %d features after %s mask",
        config.id,
        len(feature_cols),
        config.disabled_prefixes or "no",
    )

    try:
        folds = group_kfold_splits(df, n_splits=n_splits, group_col=locus_col, seed=seed)
    except ValueError as exc:
        return AblationResult(
            config_id=config.id,
            fold_outcomes=(),
            error=f"GroupKFold failed: {exc}",
        )

    outcomes: list[FoldOutcome] = []
    for k, (train_idx, val_idx) in enumerate(folds):
        try:
            outcome = _run_one_fold(
                config=config,
                fold_idx=k,
                train_idx=train_idx,
                val_idx=val_idx,
                df=df,
                feature_cols=feature_cols,
                label_col=label_col,
                tissue_col=tissue_col,
                locus_col=locus_col,
                time_budget_s=time_budget_s,
                seed=seed,
                alpha_mapie=alpha_mapie,
                n_cal_min=n_cal_min,
            )
            outcomes.append(outcome)
        except Exception as exc:
            _LOG.error("ablation %s fold=%d failed: %s", config.id, k, exc)
            return AblationResult(
                config_id=config.id,
                fold_outcomes=tuple(outcomes),
                error=f"fold {k} failed: {exc}",
            )

    return AblationResult(config_id=config.id, fold_outcomes=tuple(outcomes))


def run_full_matrix(
    configs: dict[str, AblationConfig],
    df: pl.DataFrame,
    *,
    label_col: str = "label",
    tissue_col: str = "tissue",
    locus_col: str = "locus_id",
    n_splits: int = 5,
    time_budget_s: int = 120,
    seed: int = SEED,
    alpha_mapie: float = 0.10,
    n_cal_min: int = 200,
) -> dict[str, AblationResult]:
    """Run every config in `configs` and return a dict by config_id.

    Failures are recorded inside the corresponding `AblationResult.error`;
    they do NOT abort the rest of the matrix.
    """
    out: dict[str, AblationResult] = {}
    for cid, config in configs.items():
        _LOG.info("→ Starting ablation %s (%s)", cid, config.name)
        out[cid] = run_ablation(
            config,
            df,
            label_col=label_col,
            tissue_col=tissue_col,
            locus_col=locus_col,
            n_splits=n_splits,
            time_budget_s=time_budget_s,
            seed=seed,
            alpha_mapie=alpha_mapie,
            n_cal_min=n_cal_min,
        )
    return out
