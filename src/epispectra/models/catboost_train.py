"""FLAML-tuned CatBoost training under GroupKFold (`docs/v2.1_04 §2`).

Mirrors `epispectra.models.lightgbm_train.train_with_flaml` so the dispatcher
in `models.train.train_model` can swap backends without touching downstream
calibration or evaluation code.  CatBoost-specific hyperparameters per
v2.1 §2 table:

    auto_class_weights = "Balanced"   (CatBoost equivalent of scale_pos_weight)
    bootstrap_type     = "Bernoulli"  (subsample-based variance reduction)
    ordered boosting   = enabled      (target-leakage reduction on 5-fold CV)

CatBoost is the recommended backend when the feature mix contains
*categorical* columns (e.g. ``vep_consequence``, ``chromHMM_state``).  On
EpiSpectra's current all-numeric feature parquet its native strength is
mostly idle, hence the v2.1 default remains FLAML+LightGBM and CatBoost is
an optional extra (`pyproject.toml [project.optional-dependencies]`).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

from epispectra.models.lightgbm_train import TrainOutcome
from epispectra.util.logging import get_logger
from epispectra.util.seeds import SEED

_LOG = get_logger(__name__)

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]


def _build_catboost_custom_hp(auto_balanced: bool) -> dict[str, dict[str, dict[str, Any]]]:
    """Pin CatBoost-only HPs that don't belong in FLAML ``starting_points``.

    ``auto_class_weights`` is a CatBoost constructor parameter, not a
    FLAML-tuned search HP; we fix it via ``custom_hp`` so the search space
    receives the right kwargs without polluting warm-start configs.
    """
    if not auto_balanced:
        return {}
    return {
        "catboost": {
            "auto_class_weights": {
                "domain": "Balanced",
                "init_value": "Balanced",
                "low_cost_init_value": "Balanced",
            },
            "bootstrap_type": {
                "domain": "Bernoulli",
                "init_value": "Bernoulli",
                "low_cost_init_value": "Bernoulli",
            },
        }
    }


def train_with_flaml_catboost(
    X_train: FloatArray,
    y_train: IntArray,
    groups_train: IntArray,
    feature_names: tuple[str, ...],
    time_budget_s: int = 120,
    seed: int = SEED,
    metric: str = "ap",
    n_jobs: int = 80,
    n_splits: int = 5,
    auto_balanced: bool = False,
) -> tuple[Any, TrainOutcome]:
    """Fit ``flaml.AutoML`` with the CatBoost estimator under GroupKFold.

    Contract matches ``lightgbm_train.train_with_flaml`` so the dispatcher
    can call either backend interchangeably.
    """
    from flaml.automl.automl import AutoML

    if X_train.ndim != 2:
        raise ValueError(f"X_train must be 2-D, got shape {X_train.shape}")
    if y_train.shape[0] != X_train.shape[0]:
        raise ValueError(
            f"y_train shape {y_train.shape} mismatch with X_train rows {X_train.shape[0]}"
        )
    if groups_train.shape[0] != X_train.shape[0]:
        raise ValueError(f"groups_train shape {groups_train.shape} mismatch with X_train rows")
    if len(feature_names) != X_train.shape[1]:
        raise ValueError(
            f"feature_names length {len(feature_names)} != n_features {X_train.shape[1]}"
        )
    unique_classes = np.unique(y_train)
    if unique_classes.shape[0] != 2:
        raise ValueError(
            "train_with_flaml_catboost expects binary labels with both classes; "
            f"observed classes={unique_classes.tolist()}"
        )

    settings: dict[str, Any] = {
        "task": "classification",
        "estimator_list": ["catboost"],
        "metric": metric,
        "time_budget": int(time_budget_s),
        "seed": int(seed),
        "n_jobs": int(n_jobs),
        "eval_method": "cv",
        "n_splits": int(n_splits),
        "split_type": "group",
        "groups": groups_train,
        "verbose": 1,
        "auto_augment": False,
        "custom_hp": _build_catboost_custom_hp(auto_balanced=auto_balanced),
    }

    _LOG.info(
        "FLAML+CatBoost training: n=%d, p=%d, time_budget=%ds, metric=%s, "
        "seed=%d, auto_balanced=%s",
        X_train.shape[0],
        X_train.shape[1],
        time_budget_s,
        metric,
        seed,
        auto_balanced,
    )

    automl = AutoML()
    automl.fit(X_train=X_train, y_train=y_train, **settings)

    outcome = TrainOutcome(
        best_config=dict(automl.best_config) if automl.best_config else {},
        best_loss=(float(automl.best_loss) if automl.best_loss is not None else float("nan")),
        feature_names=tuple(feature_names),
        time_budget_s=int(time_budget_s),
        seed=int(seed),
    )
    _LOG.info(
        "FLAML+CatBoost done: best_loss=%.6g, best_config=%s",
        outcome.best_loss,
        outcome.best_config,
    )
    return automl, outcome
