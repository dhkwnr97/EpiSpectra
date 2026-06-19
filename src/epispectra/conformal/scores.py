"""Non-conformity scores for split-conformal classification.

Authoritative definition (`docs/v2_02 §6`):

    s_i = 1 − f̂(X_i)[Y_i]

where `f̂(X)[y]` is the predicted probability of class `y` for input `X`.

Intuition: the more confident the model is in the correct class, the smaller
the non-conformity. A score of 0 means the model assigned probability 1 to
the truth; a score of 1 means the model assigned probability 0 to the truth.

For multi-class output, `f̂(X)` is a length-K probability vector. For binary
classification (our case in M3), it's `(p_0, p_1)`.

§0.5 reference cross-check: independently computed `1.0 - predict_proba(X)[range(n), y]`
must match `nonconformity_score_classification(probs, y)` to machine precision.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]


def nonconformity_score_classification(
    probs: FloatArray,
    y_true: IntArray,
) -> FloatArray:
    """Per-sample non-conformity scores `s_i = 1 − f̂(X_i)[Y_i]`.

    Parameters
    ----------
    probs:
        Shape `(n_samples, n_classes)` predicted probabilities. Each row
        should sum to ≈ 1 (we do NOT re-normalize — bad probabilities are
        a P5 violation the caller should have caught upstream).
    y_true:
        Shape `(n_samples,)` integer class labels. For binary classification
        with classes `{0, 1}`, values in `{0, 1}`.

    Returns
    -------
    np.ndarray
        Shape `(n_samples,)`, dtype `float64`. Each `s_i ∈ [0, 1]` modulo
        numerical noise from probabilities that don't quite sum to 1.

    Raises
    ------
    ValueError
        If shape mismatch or `y_true` contains a label not in `[0, n_classes)`.
    """
    probs = np.asarray(probs, dtype=np.float64)
    y_true = np.asarray(y_true, dtype=np.int64)

    if probs.ndim != 2:
        raise ValueError(f"probs must be 2-D (n_samples, n_classes), got shape {probs.shape}")
    n_samples, n_classes = probs.shape
    if y_true.shape != (n_samples,):
        raise ValueError(f"y_true must have shape ({n_samples},), got {y_true.shape}")
    if y_true.min() < 0 or y_true.max() >= n_classes:
        raise ValueError(
            f"y_true contains class labels outside [0, {n_classes}); "
            f"min={y_true.min()}, max={y_true.max()}"
        )

    # Vectorized lookup: probs[i, y_true[i]] for every i
    p_true = probs[np.arange(n_samples), y_true]
    return 1.0 - p_true
