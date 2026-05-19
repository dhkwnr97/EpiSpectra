"""FLAML-tuned LightGBM training with GroupKFold respect.

Defaults per `docs/v2_04 §2`:

    estimator_list   = ["lgbm"]
    time_budget      = 120 s
    metric           = "ap"          (== Average Precision, == AUPRC)
    eval_method      = "cv"
    split_type       = "group"
    n_splits         = 5
    is_unbalance     = True          (class imbalance)
    random_state     = 42
    n_jobs           = 80            (lab server, leave 8 cores for OS)

The `split_type="group"` + `groups=...` combination makes FLAML's internal CV
honor our `locus_id` grouping, so HPO is done with GroupKFold throughout.

§0.5 cross-check on the eval metric: FLAML's `"ap"` is the same Average
Precision as `sklearn.metrics.average_precision_score`. We verify this on
synthetic data in `tests/test_lightgbm_train.py` by training with `metric="ap"`
and confirming the optimized loss matches `1 − AP` on the held-out fold.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from epispectra.util.logging import get_logger
from epispectra.util.seeds import SEED

_LOG = get_logger(__name__)


@dataclass(frozen=True)
class TrainOutcome:
    """Diagnostics from a single FLAML training run."""

    best_config: dict[str, Any]
    best_loss: float
    feature_names: tuple[str, ...]
    time_budget_s: int
    seed: int


def train_with_flaml(
    X_train: np.ndarray,
    y_train: np.ndarray,
    groups_train: np.ndarray,
    feature_names: tuple[str, ...],
    time_budget_s: int = 120,
    seed: int = SEED,
    metric: str = "ap",
    n_jobs: int = 80,
    n_splits: int = 5,
    is_unbalance: bool = True,
    extra_starting_points: dict[str, Any] | None = None,
) -> tuple[Any, TrainOutcome]:
    """Fit `flaml.AutoML` with LightGBM under GroupKFold.

    Parameters
    ----------
    X_train, y_train:
        Feature matrix and binary labels for the TRAINING half (chr1-7, 9-21).
    groups_train:
        `locus_id` per row — passed as `groups=` so FLAML's internal CV
        respects the project's GroupKFold rule.
    feature_names:
        Column names for traceability + later SHAP attribution.
    time_budget_s:
        Wall-clock budget for the AutoML search. Default 120 s.
    seed:
        Reproducibility seed.
    metric:
        FLAML eval metric. `"ap"` (Average Precision) per blueprint.
    n_jobs:
        Parallelism. Default 80 (lab server convention from `docs/v2_07 §3`).
    n_splits:
        Number of CV folds inside FLAML. Default 5.
    is_unbalance:
        LightGBM class-imbalance handling. `True` per blueprint.
    extra_starting_points:
        Optional warm-start configs for FLAML (e.g. previous best HPs).

    Returns
    -------
    (automl, TrainOutcome)
        `automl` is the fitted `flaml.AutoML` object; downstream code calls
        `automl.predict_proba(X)`. The dataclass captures the search outcome.
    """
    from flaml import AutoML  # noqa: PLC0415

    if X_train.ndim != 2:
        raise ValueError(f"X_train must be 2-D, got shape {X_train.shape}")
    if y_train.ndim != 1 or y_train.shape[0] != X_train.shape[0]:
        raise ValueError(
            f"y_train shape {y_train.shape} mismatch with X_train rows {X_train.shape[0]}"
        )
    if groups_train.shape[0] != X_train.shape[0]:
        raise ValueError(
            f"groups_train shape {groups_train.shape} mismatch with X_train rows"
        )
    if len(feature_names) != X_train.shape[1]:
        raise ValueError(
            f"feature_names length {len(feature_names)} != n_features "
            f"{X_train.shape[1]}"
        )

    settings: dict[str, Any] = {
        "task": "classification",
        "estimator_list": ["lgbm"],
        "metric": metric,
        "time_budget": int(time_budget_s),
        "seed": int(seed),
        "n_jobs": int(n_jobs),
        "eval_method": "cv",
        "n_splits": int(n_splits),
        "split_type": "group",
        "groups": groups_train,
        "verbose": 1,
    }

    # is_unbalance is a LightGBM parameter; FLAML forwards via the starting-point
    # mechanism so we set it as a custom hp starting point.
    starting_points: dict[str, dict[str, Any]] = {
        "lgbm": {"is_unbalance": bool(is_unbalance)},
    }
    if extra_starting_points is not None:
        starting_points["lgbm"].update(extra_starting_points)
    settings["starting_points"] = starting_points

    _LOG.info(
        "FLAML+LightGBM training: n=%d, p=%d, time_budget=%ds, metric=%s, seed=%d",
        X_train.shape[0], X_train.shape[1], time_budget_s, metric, seed,
    )

    automl = AutoML()
    automl.fit(X_train=X_train, y_train=y_train, **settings)

    outcome = TrainOutcome(
        best_config=dict(automl.best_config) if automl.best_config else {},
        best_loss=float(automl.best_loss) if automl.best_loss is not None else float("nan"),
        feature_names=tuple(feature_names),
        time_budget_s=int(time_budget_s),
        seed=int(seed),
    )
    _LOG.info(
        "FLAML done: best_loss=%.6g, best_config=%s",
        outcome.best_loss, outcome.best_config,
    )
    return automl, outcome


def save_lightgbm_native(automl: Any, path: Path) -> Path:
    """Persist the inner LightGBM booster in LightGBM's native text format.

    This is the canonical artifact (`docs/v2_03 §11 artifacts/lightgbm_final.txt`).
    We use the native format rather than pickle because:
    - Cross-version forward compatibility within `lightgbm 4.x`.
    - Text format is git-diffable.
    - Independent of Python pickle protocol changes.
    """
    booster = _extract_booster(automl)
    path.parent.mkdir(parents=True, exist_ok=True)
    booster.save_model(str(path))
    return path


def _extract_booster(automl: Any) -> Any:
    """Pull the underlying LightGBM Booster out of a fitted FLAML AutoML.

    FLAML wraps the LightGBM estimator; the `.model.estimator` attribute is
    the LGBMClassifier; its `.booster_` is the native Booster. We go through
    multiple attribute paths because the wrapping has changed across FLAML
    minor versions.
    """
    candidates = [
        getattr(getattr(automl, "model", None), "estimator", None),
        getattr(automl, "_trained_estimator", None),
        automl,
    ]
    for c in candidates:
        booster = getattr(c, "booster_", None)
        if booster is not None:
            return booster
    raise RuntimeError(
        "Could not locate LightGBM Booster on the fitted AutoML object. "
        "Confirm flaml + lightgbm versions match docs/v2_07 §1."
    )
