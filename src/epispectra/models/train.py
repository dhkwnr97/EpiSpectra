r"""Backend dispatcher for L5 classifier training (`docs/v2.1_05 §2.5`).

EpiSpectra's v2.1 reduced ablation matrix runs three L5 backends over the
same feature parquet + ``GroupKFold(locus_id)`` split:

    --backend autogluon       default (v0.3.x); AutoGluon best_v150
    --backend flaml_lgbm      FLAML + LightGBM
    --backend flaml_catboost  A6 row; FLAML + CatBoost

This module is the single dispatcher: all three callable entry points share
the same ``(estimator_or_adapter, TrainOutcome)`` contract, and downstream
calibration + metrics code consumes whichever object comes back.  AutoGluon and
LightGBM are core dependencies; CatBoost is installed only when the
``[project.optional-dependencies]`` ``catboost`` extra is selected
(``uv sync --extra catboost``); a missing import is reported with a helpful
message rather than swallowed.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import numpy as np
import numpy.typing as npt

from epispectra.models.lightgbm_train import (
    TrainOutcome,
    save_lightgbm_native,
    train_with_fixed_lgbm,
    train_with_flaml,
)
from epispectra.util.logging import get_logger
from epispectra.util.seeds import SEED

_LOG = get_logger(__name__)

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]

Backend = Literal["flaml_lgbm", "flaml_catboost", "autogluon"]
SUPPORTED_BACKENDS: tuple[Backend, ...] = ("flaml_lgbm", "flaml_catboost", "autogluon")




def train_model(
    backend: Backend,
    X_train: FloatArray,
    y_train: IntArray,
    groups_train: IntArray,
    feature_names: tuple[str, ...],
    *,
    time_budget_s: int = 120,
    seed: int = SEED,
    n_jobs: int = 8,
    save_dir: Path | None = None,
    imbalance: str = "natural",
    lgbm_fixed_config: dict[str, Any] | None = None,
    **kwargs: Any,
) -> tuple[Any, TrainOutcome]:
    """Dispatch to the requested backend's training entry point.

    Returns
    -------
    (estimator_or_adapter, TrainOutcome)
        For ``flaml_lgbm`` / ``flaml_catboost`` the first element is the
        fitted ``flaml.AutoML`` object (it already exposes
        ``predict_proba``).  For ``autogluon`` it is an
        ``AutoGluonPredictProbaAdapter`` wrapping the predictor.  Either way
        ``.predict_proba(X)`` is the only method the calibration + metrics
        code calls.
    """
    if backend not in SUPPORTED_BACKENDS:
        raise ValueError(f"Unsupported backend {backend!r}; expected one of {SUPPORTED_BACKENDS}")
    _LOG.info(
        "Dispatching L5 training to backend=%s time_budget_s=%d n_jobs=%d",
        backend,
        time_budget_s,
        n_jobs,
    )

    balanced = imbalance == "balanced"

    if backend == "flaml_lgbm":
        if lgbm_fixed_config is not None:
            _LOG.info("Using fixed LightGBM config; skipping FLAML search.")
            return train_with_fixed_lgbm(
                X_train=X_train,
                y_train=y_train,
                groups_train=groups_train,
                feature_names=feature_names,
                params=lgbm_fixed_config,
                seed=seed,
                n_jobs=n_jobs,
                is_unbalance=balanced,
            )

        return train_with_flaml(
            X_train=X_train,
            y_train=y_train,
            groups_train=groups_train,
            feature_names=feature_names,
            time_budget_s=time_budget_s,
            seed=seed,
            n_jobs=n_jobs,
            is_unbalance=balanced,
            **kwargs,
        )

    if backend == "flaml_catboost":
        # The CatBoost module is imported lazily by FLAML inside its
        # CatBoostEstimator constructor, so importing our wrapper does NOT
        # trigger a meaningful ImportError when the extra is missing.  Probe
        # availability first via importlib so we surface a friendly hint
        # before FLAML's deep-stack ModuleNotFoundError.
        try:
            import catboost  # noqa: F401

            from epispectra.models.catboost_train import train_with_flaml_catboost
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "Backend 'flaml_catboost' requires the catboost extra. "
                "Install it with `uv sync --extra catboost`."
            ) from exc

        return train_with_flaml_catboost(
            X_train=X_train,
            y_train=y_train,
            groups_train=groups_train,
            feature_names=feature_names,
            time_budget_s=time_budget_s,
            seed=seed,
            n_jobs=n_jobs,
            auto_balanced=balanced,
            **kwargs,
        )

    # backend == "autogluon"
    try:
        from autogluon.tabular import TabularPredictor  # noqa: F401

        from epispectra.models.autogluon_train import train_with_autogluon
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "Backend 'autogluon' could not import autogluon.tabular. It is a core "
            "dependency (v0.3.x default backend); reinstall the environment with "
            "`uv sync`."
        ) from exc

    return train_with_autogluon(
        X_train=X_train,
        y_train=y_train,
        groups_train=groups_train,
        feature_names=feature_names,
        time_budget_s=time_budget_s,
        seed=seed,
        n_jobs=n_jobs,
        save_dir=save_dir,
        balance_classes=balanced,
        **kwargs,
    )


def save_backend_artifact(
    backend: Backend,
    model: Any,
    out_path: Path,
) -> Path:
    """Persist the fitted L5 backend's native artifact at ``out_path``.

    * ``flaml_lgbm``: writes a LightGBM ``.txt`` booster (existing path).
    * ``flaml_catboost``: writes a CatBoost ``.cbm`` model.
    * ``autogluon``: ``predictor.save(path)`` writes a directory of artifacts;
      ``out_path`` is treated as the directory root.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if backend == "flaml_lgbm":
        return save_lightgbm_native(model, out_path)

    if backend == "flaml_catboost":
        # The FLAML wrapper carries the CatBoost estimator at .model.estimator;
        # we save in CatBoost's native binary format for cross-version safety.
        candidates = [
            getattr(getattr(model, "model", None), "estimator", None),
            getattr(model, "_trained_estimator", None),
            model,
        ]
        for c in candidates:
            save_fn = getattr(c, "save_model", None)
            if callable(save_fn):
                save_fn(str(out_path), format="cbm")
                return out_path
        raise RuntimeError("Could not locate CatBoost estimator on the AutoML object")

    if backend == "autogluon":
        # AutoGluon writes a directory tree; out_path is the root.
        adapter = model  # AutoGluonPredictProbaAdapter
        underlying = getattr(adapter, "_p", None)
        if underlying is None or not hasattr(underlying, "save"):
            raise RuntimeError("AutoGluon adapter has no save-capable predictor")
        underlying.save(str(out_path))
        return out_path

    raise ValueError(f"Unsupported backend {backend!r}")
