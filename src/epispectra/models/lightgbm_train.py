r"""FLAML-tuned LightGBM training with GroupKFold respect.

Defaults per `docs/v2_04 §2`:

    estimator_list   = ["lgbm"]
    time_budget      = 120 s
    metric           = "ap"          (== Average Precision, == AUPRC)
    eval_method      = "cv"
    split_type       = "group"
    n_splits         = 5
    is_unbalance     = True          (fixed via FLAML custom_hp)
    auto_augment     = False         (no hidden rare-class augmentation)
    random_state     = 42
    n_jobs           = 80            (lab server, leave 8 cores for OS)

The `split_type="group"` + `groups=...` combination makes FLAML's internal CV
honor our `locus_id` grouping, so HPO is done with GroupKFold throughout.

Important FLAML contract:
- `starting_points` is only for warm-starting FLAML search-space HP configs.
- LightGBM estimator parameters that are not in FLAML's default search space,
  such as `is_unbalance`, must not be passed through `starting_points`.
- Here, `is_unbalance` is fixed through FLAML `custom_hp`.

§0.5 cross-check on the eval metric: FLAML's `"ap"` is the same Average
Precision as `sklearn.metrics.average_precision_score`. We verify this on
synthetic data in `tests/test_lightgbm_train.py` by training with `metric="ap"`
and confirming the optimized loss matches `1 - AP` on the held-out fold.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from epispectra.util.logging import get_logger
from epispectra.util.seeds import SEED

_LOG = get_logger(__name__)

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]


@dataclass(frozen=True)
class TrainOutcome:
    """Diagnostics from a single FLAML training run."""

    best_config: dict[str, Any]
    best_loss: float
    feature_names: tuple[str, ...]
    time_budget_s: int
    seed: int


@dataclass(frozen=True)
class FLAMLPredictProbaAdapter:
    """Preserve feature-name alignment when predicting with FLAML/LightGBM."""

    _model: Any
    feature_names: tuple[str, ...]

    def _to_frame(self, X: FloatArray | pd.DataFrame) -> pd.DataFrame:
        if isinstance(X, pd.DataFrame):
            missing = set(self.feature_names) - set(X.columns)
            extra = set(X.columns) - set(self.feature_names)
            if missing or extra:
                raise ValueError(
                    f"Feature schema mismatch: missing={sorted(missing)}, extra={sorted(extra)}"
                )
            return X.loc[:, list(self.feature_names)]

        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim != 2:
            raise ValueError(f"X must be 2-D, got shape {arr.shape}")
        if arr.shape[1] != len(self.feature_names):
            raise ValueError(f"X has {arr.shape[1]} columns, expected {len(self.feature_names)}")
        return pd.DataFrame(arr, columns=list(self.feature_names))

    def predict_proba(self, X: FloatArray | pd.DataFrame) -> FloatArray:
        X_df = self._to_frame(X)

        # FLAML AutoML was fitted from numpy in this pipeline.
        # Passing a DataFrame back into AutoML.predict_proba can trigger
        # DataTransformer state errors. Predict directly through the inner
        # LightGBM sklearn estimator instead, preserving feature names.
        estimator = _extract_lgbm_estimator(self._model)
        probs = estimator.predict_proba(X_df)

        return np.asarray(probs, dtype=np.float64)


def train_with_fixed_lgbm(
    X_train, y_train, groups_train, feature_names, *,
    params, seed=SEED, is_unbalance=False, **_ignored,
):
    """FLAML 탐색 없이 고정 hyperparameter로 LGBMClassifier 1개 학습.
    (adapter, TrainOutcome) 계약 동일 → CP/SHAP/save 경로 그대로 작동."""
    from lightgbm import LGBMClassifier
    cfg = dict(params)
    cfg["random_state"] = int(seed)
    cfg["is_unbalance"] = bool(is_unbalance)
    cfg.setdefault("n_jobs", -1)
    cfg.setdefault("verbosity", -1)
    X_df = pd.DataFrame(X_train, columns=list(feature_names))
    clf = LGBMClassifier(**cfg).fit(X_df, y_train)
    outcome = TrainOutcome(best_config=cfg, best_loss=float("nan"),
                           feature_names=tuple(feature_names),
                           time_budget_s=0, seed=int(seed))
    return FLAMLPredictProbaAdapter(_model=clf, feature_names=tuple(feature_names)), outcome
    

def _build_lgbm_custom_hp(is_unbalance: bool) -> dict[str, dict[str, dict[str, bool]]]:
    """Return FLAML custom_hp that fixes LightGBM imbalance handling.

    `is_unbalance` is a LightGBM estimator parameter, but it is not a valid
    FLAML `starting_points` key. Adding it as a constant custom hyperparameter
    extends FLAML's lgbm search space with a fixed value.
    """
    value = bool(is_unbalance)
    return {
        "lgbm": {
            "is_unbalance": {
                "domain": value,
                "init_value": value,
                "low_cost_init_value": value,
            }
        }
    }


def _sanitize_starting_points(
    extra_starting_points: dict[str, Any] | None,
) -> dict[str, dict[str, Any]] | None:
    """Keep only warm-start HPs that belong in FLAML `starting_points`.

    `starting_points` should be a previous FLAML config, for example
    `automl.best_config_per_estimator["lgbm"]`. It must not contain LightGBM-only
    estimator constructor parameters such as `is_unbalance`.
    """
    if extra_starting_points is None:
        return None

    unsafe_keys = {"is_unbalance"}
    safe = {k: v for k, v in extra_starting_points.items() if k not in unsafe_keys}
    if not safe:
        return None
    return {"lgbm": safe}


def train_with_flaml(
    X_train: FloatArray,
    y_train: IntArray,
    groups_train: IntArray,
    feature_names: tuple[str, ...],
    time_budget_s: int = 120,
    seed: int = SEED,
    metric: str = "ap",
    n_jobs: int = 80,
    n_splits: int = 5,
    is_unbalance: bool = False,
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
        LightGBM class-imbalance handling. Fixed via FLAML `custom_hp`, not
        `starting_points`.
    extra_starting_points:
        Optional warm-start configs for FLAML, e.g. a previous
        `automl.best_config_per_estimator["lgbm"]`. LightGBM-only constructor
        params such as `is_unbalance` are filtered out.

    Returns
    -------
    (automl, TrainOutcome)
        `automl` is the fitted `flaml.AutoML` object; downstream code calls
        `automl.predict_proba(X)`. The dataclass captures the search outcome.
    """
    from flaml.automl.automl import AutoML

    if X_train.ndim != 2:
        raise ValueError(f"X_train must be 2-D, got shape {X_train.shape}")
    if y_train.ndim != 1 or y_train.shape[0] != X_train.shape[0]:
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
            "train_with_flaml expects binary labels with both classes present; "
            f"observed classes={unique_classes.tolist()}"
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
        # EpiSpectra uses explicit LightGBM imbalance handling. Keep FLAML's
        # rare-class augmentation off so variant rows are not implicitly cloned.
        "auto_augment": False,
        "custom_hp": _build_lgbm_custom_hp(is_unbalance=is_unbalance),
    }

    starting_points = _sanitize_starting_points(extra_starting_points)
    if starting_points is not None:
        settings["starting_points"] = starting_points

    _LOG.info(
        "FLAML+LightGBM training: n=%d, p=%d, time_budget=%ds, metric=%s, "
        "seed=%d, n_jobs=%d, auto_balanced=%s",
        X_train.shape[0],
        X_train.shape[1],
        time_budget_s,
        metric,
        seed,
        n_jobs,
        is_unbalance,
    )

    # v2.1 provenance fix: feed FLAML a named DataFrame so the underlying
    # LightGBM Booster persists feature names (instead of generic Column_<i>
    # placeholders).  The facade's _align_feature_columns relies on these
    # names to do schema-drift alignment; an unnamed booster breaks alignment
    # and forces a retrain.  Pandas conversion is cheap (a view over the
    # numpy buffer) — no copy in the common float64-contiguous case.
    X_train_df = pd.DataFrame(X_train, columns=list(feature_names))
    automl = AutoML()
    automl.fit(X_train=X_train_df, y_train=y_train, **settings)

    outcome = TrainOutcome(
        best_config=dict(automl.best_config) if automl.best_config else {},
        best_loss=float(automl.best_loss) if automl.best_loss is not None else float("nan"),
        feature_names=tuple(feature_names),
        time_budget_s=int(time_budget_s),
        seed=int(seed),
    )
    _LOG.info(
        "FLAML done: best_loss=%.6g, best_config=%s",
        outcome.best_loss,
        outcome.best_config,
    )
    return FLAMLPredictProbaAdapter(
        _model=automl,
        feature_names=tuple(feature_names),
    ), outcome


def save_lightgbm_native(automl: Any, path: Path) -> Path:
    """Persist the inner LightGBM booster in LightGBM's native text format.

    This is the canonical artifact (`docs/v2_03 §11 artifacts/lightgbm_final.txt`).
    We use the native format rather than pickle because:
    - Cross-version forward compatibility within `lightgbm 4.x`.
    - Text format is git-diffable.
    - Independent of Python pickle protocol changes.
    """
    inner = getattr(automl, "_model", automl)
    booster = _extract_booster(inner)
    path.parent.mkdir(parents=True, exist_ok=True)
    booster.save_model(str(path))
    return path


def _extract_lgbm_estimator(automl: Any) -> Any:
    """Pull the sklearn LGBMClassifier out of a fitted FLAML AutoML object."""
    candidates = [
        getattr(getattr(automl, "model", None), "estimator", None),
        getattr(automl, "_trained_estimator", None),
        automl,
    ]
    for c in candidates:
        if hasattr(c, "predict_proba") and hasattr(c, "booster_"):
            return c
    raise RuntimeError(
        "Could not locate LightGBM sklearn estimator on the fitted AutoML object. "
        "Confirm flaml + lightgbm versions match docs/v2_07 §1."
    )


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
