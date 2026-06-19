r"""AutoGluon `best_v150` training + Mondrian-compatible predict_proba adapter.

Per ``docs/v2.1_05 §2.5 L5`` (A7 ablation row) AutoGluon is supported as an
alternative backend.  Its sklearn surface is partial — `predict_proba` returns
a pandas DataFrame by default, the class-order convention shifts across
1.x minor versions, and there is no scikit ``fit(X, y)`` signature that
plays nicely with MAPIE — so we wrap the fitted predictor in a thin adapter.

The adapter is the literal "thin Mondrian split-CP wrapper" the v2.1 §2.5 L6
interaction field calls for: it exposes ``predict_proba(X) -> (n, n_classes)``
in the column order ``[neg, pos]``, which is exactly what
``MondrianConformalClassifier.fit(probs, y, groups)`` already consumes
(verified at ``src/epispectra/conformal/mondrian.py``).  No Mondrian changes
are required — the project's Mondrian CP is framework-agnostic by design.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from epispectra.models.lightgbm_train import TrainOutcome
from epispectra.util.logging import get_logger
from epispectra.util.seeds import SEED

_LOG = get_logger(__name__)

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]


class AutoGluonPredictProbaAdapter:
    """Translate AutoGluon's ``TabularPredictor`` to a sklearn-shaped surface.

    ``MondrianConformalClassifier.fit(probs, y, groups)`` consumes a raw
    ``(n, n_classes)`` numpy array.  This adapter is the only object the
    conformal layer touches when the L5 backend is AutoGluon.
    """

    def __init__(self, predictor: Any, feature_names: tuple[str, ...]) -> None:
        self._p = predictor
        self._feature_names = tuple(feature_names)
        # AutoGluon's class order is taken from the label column; we cache it
        # so ``predict_proba`` returns ``[neg, pos]`` column order regardless
        # of which order AutoGluon picked internally.
        class_order = list(predictor.class_labels)
        if set(class_order) != {0, 1} and set(class_order) != {"0", "1"}:
            raise ValueError(
                "AutoGluonPredictProbaAdapter expects binary 0/1 labels; "
                f"got class_labels={class_order}"
            )
        # Normalize int / str labels to int.
        self._class_order = [int(c) for c in class_order]

    def predict_proba(self, X: FloatArray) -> FloatArray:
        """Return ``(n, 2)`` probabilities in ``[neg, pos]`` column order."""
        df = pd.DataFrame(X, columns=pd.Index(list(self._feature_names)))
        proba_df = self._p.predict_proba(df, as_pandas=True)
        # Re-order columns so position 1 is always the positive class (1).
        cols = list(proba_df.columns)
        if 0 in cols and 1 in cols:
            ordered = proba_df[[0, 1]]
        elif "0" in cols and "1" in cols:
            ordered = proba_df[["0", "1"]]
        else:
            raise RuntimeError(f"AutoGluon predict_proba returned unexpected columns: {cols}")
        return np.asarray(ordered.to_numpy(), dtype=np.float64)


def train_with_autogluon(
    X_train: FloatArray,
    y_train: IntArray,
    groups_train: IntArray,
    feature_names: tuple[str, ...],
    time_budget_s: int = 120,
    seed: int = SEED,
    metric: str = "roc_auc",
    presets: str = "best_v150",
    n_jobs: int = 8,
    save_dir: Path | None = None,
) -> tuple[AutoGluonPredictProbaAdapter, TrainOutcome]:
    """Fit ``autogluon.tabular.TabularPredictor`` with the v2.1 §2 settings.

    Notes
    -----
    * ``num_bag_folds=0`` per v2.1 §2 to avoid double-splitting on top of
      EpiSpectra's outer ``GroupKFold``.
    * ``groups_train`` is recorded as a column on the input frame for
      provenance but AutoGluon does **not** consume it natively — the
      caller is expected to have already split out the holdout / calibration
      half via the same ``locus_id`` grouping the FLAML path uses.
    * The wrapped object is the adapter, not the raw predictor; downstream
      Mondrian + metrics code calls ``adapter.predict_proba(X)``.
    """
    try:
        from autogluon.tabular import TabularPredictor
    except ImportError as e:
        raise ImportError("AutoGluon backend requires: uv add autogluon.tabular") from e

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

    label_col = "label"
    train_df = pd.DataFrame(X_train, columns=pd.Index(list(feature_names)))
    train_df[label_col] = y_train.astype(np.int64)

    _LOG.info(
        "AutoGluon training: n=%d, p=%d, time_limit=%ds, presets=%s, seed=%d, n_jobs=%d",
        X_train.shape[0],
        X_train.shape[1],
        time_budget_s,
        presets,
        seed,
        n_jobs,
    )
    predictor_kwargs: dict[str, Any] = {}
    if save_dir is not None:
        predictor_kwargs["path"] = str(save_dir)
    if balance_classes:
        # AutoGluon internally handles inverse-frequency weighting (no separate SMOTE needed)
        predictor_kwargs["sample_weight"] = "balance_weight"

    predictor = TabularPredictor(
        label=label_col,
        eval_metric=metric,
        problem_type="binary",
        positive_class=1,
        **predictor_kwargs,
    ).fit(
        train_df,
        presets=presets,
        time_limit=int(time_budget_s),
        num_cpus=int(n_jobs),
        num_bag_folds=0,
        num_bag_sets=1,
        verbosity=1,
    )

    adapter = AutoGluonPredictProbaAdapter(predictor, feature_names=feature_names)

    outcome = TrainOutcome(
        best_config={
            "presets": presets,
            "num_cpus": int(n_jobs),
            "training_surrogate_metric": metric,
            "final_primary_metric": "auprc",
        },
        best_loss=float("nan"),  # AutoGluon does not expose a single best_loss equivalent
        feature_names=tuple(feature_names),
        time_budget_s=int(time_budget_s),
        seed=int(seed),
    )
    _LOG.info("AutoGluon done: presets=%s, save_dir=%s", presets, save_dir)
    return adapter, outcome
