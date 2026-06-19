"""SHAP attribution via TreeExplainer.

Critical P4 guard (`docs/v2_04 §1 P4`):

    SHAP magnitudes are NOT p-values. Never phrase `|SHAP|` as a significance
    claim in the manuscript. The principled output of EpiSpectra is the
    Mondrian prediction set, not per-feature p-values.

This module aggregates `|SHAP|` per feature GROUP (alphagenome / dft / graph /
finemap / GPW / AGW) using the column-prefix convention from `features/assemble.py`:

    ag_*       → "alphagenome"
    dft_*      → "fourier"
    graph__*   → "graph"
    finemap__* → "fine-mapping"
    gpw__*     → "wavelet/GPW"
    agw__*     → "wavelet/AGW"

Aggregation is the mean absolute SHAP within each group across samples;
this is the natural "lens contribution" diagnostic and feeds the M4 ablation
narrative WITHOUT making a significance claim.

§0.5 reference cross-check: `shap.TreeExplainer(booster)(X).values` is the
reference; our aggregator only sums those values into named groups. We test
that sum-over-groups equals total `|SHAP|` to machine precision.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

from epispectra.util.logging import get_logger

_LOG = get_logger(__name__)

FloatArray = npt.NDArray[np.float64]


# Mapping prefix → friendly group name. Sorted by specificity so `graph__`
# (with double underscore) is checked before `g*`.
_PREFIX_TO_GROUP: tuple[tuple[str, str], ...] = (
    ("ag_", "alphagenome"),
    ("dft_", "fourier"),
    ("graph__", "graph"),
    ("finemap__", "fine-mapping"),
    ("gpw__", "wavelet/GPW"),
    ("agw__", "wavelet/AGW"),
)


def _group_for_column(col: str) -> str:
    for prefix, group in _PREFIX_TO_GROUP:
        if col.startswith(prefix):
            return group
    return "other"


def compute_shap_values(
    booster: Any,
    X: FloatArray,
) -> FloatArray:
    """Compute SHAP values for a LightGBM booster via TreeExplainer.

    Parameters
    ----------
    booster:
        A LightGBM `Booster` (from `models.lightgbm_train._extract_booster`) OR
        a fitted estimator that `shap.TreeExplainer` accepts.
    X:
        Shape `(n_samples, n_features)`. SHAP values returned with the same
        shape (for binary classification with TreeExplainer; for multiclass
        the SDK returns `(n_samples, n_features, n_classes)`).

    Returns
    -------
    np.ndarray
        Shape `(n_samples, n_features)` (binary) or
        `(n_samples, n_features, n_classes)` (multiclass).

    Notes
    -----
    `shap.TreeExplainer` returns an `Explanation` object in shap >= 0.43; we
    extract `.values` for shape-stable downstream code.
    """
    import shap

    explainer = shap.TreeExplainer(booster)
    output = explainer(X)
    values = getattr(output, "values", output)
    return np.asarray(values, dtype=np.float64)


def shap_per_feature_group(
    shap_values: FloatArray,
    feature_names: tuple[str, ...],
) -> dict[str, float]:
    """Mean `|SHAP|` aggregated per feature-group prefix.

    Parameters
    ----------
    shap_values:
        Shape `(n_samples, n_features)` (binary) or
        `(n_samples, n_features, n_classes)` (multiclass — uses the positive
        class for the binary-equivalent report).
    feature_names:
        Length `n_features` names with project-canonical prefixes.

    Returns
    -------
    dict[str, float]
        `{group_name: mean(|SHAP|) summed across columns in that group}`.
        Per-sample, we average `|SHAP|` over samples and SUM over the columns
        in the same group (so a feature group with more columns naturally has
        a higher total). This matches the SHAP-paper convention for group
        attributions.

    Notes
    -----
    Per P4: this returns a contribution magnitude, NOT a significance test.
    Any user-facing presentation must reflect that — see `note` field on
    `epispectra.shell.schemas.ShapExplanation`.
    """
    vals = np.asarray(shap_values, dtype=np.float64)
    if vals.ndim == 3:
        # Multiclass: collapse to positive class (column 1) for binary-equivalent.
        vals = vals[..., 1]
    if vals.ndim != 2:
        raise ValueError(f"shap_values must be 2-D (or 3-D for multiclass), got shape {vals.shape}")
    if vals.shape[1] != len(feature_names):
        raise ValueError(f"feature_names length {len(feature_names)} != n_features {vals.shape[1]}")

    abs_shap_per_col = np.mean(np.abs(vals), axis=0)  # shape (n_features,)

    out: dict[str, float] = {}
    for col, magnitude in zip(feature_names, abs_shap_per_col, strict=True):
        group = _group_for_column(col)
        out[group] = out.get(group, 0.0) + float(magnitude)
    return out


def shap_per_feature(
    shap_values: FloatArray,
    feature_names: tuple[str, ...],
    top_k: int | None = None,
) -> list[tuple[str, float]]:
    """Per-column mean `|SHAP|`, optionally truncated to top-`k` features.

    Returns
    -------
    list[(name, magnitude)]
        Sorted descending by magnitude.
    """
    vals = np.asarray(shap_values, dtype=np.float64)
    if vals.ndim == 3:
        vals = vals[..., 1]
    if vals.shape[1] != len(feature_names):
        raise ValueError(f"feature_names length {len(feature_names)} != n_features {vals.shape[1]}")

    abs_shap = np.mean(np.abs(vals), axis=0)
    pairs = sorted(
        zip(feature_names, abs_shap, strict=True),
        key=lambda x: x[1],
        reverse=True,
    )
    pairs_typed: list[tuple[str, float]] = [(name, float(mag)) for name, mag in pairs]
    if top_k is not None:
        pairs_typed = pairs_typed[:top_k]
    return pairs_typed
