"""Project-canonical metrics: AUPRC (= AP), AUROC, ECE.

Per `docs/v2_04 §4`:

    Primary metric : AUPRC (Average Precision, AP).
    Secondary      : AUROC, ECE before/after Mondrian CP.

Definitions (`docs/v2_04 §4` + standard references):

    AUPRC = Σ_n (R_n − R_{n−1}) · P_n           Average Precision (step-sum form)
    AUROC = ∫_0^1 TPR(FPR^{-1}(t)) dt            via trapezoidal sum on (FPR, TPR)
    ECE   = Σ_b (|B_b| / n) · |acc(B_b) − conf(B_b)|

where `acc(B_b)` is the empirical accuracy in confidence bin `b` and
`conf(B_b)` is the mean predicted probability in bin `b`. Number of bins
defaults to 15 (`docs/v2_04 §4`).

§0.5 reference cross-checks:
- AUPRC vs `sklearn.metrics.average_precision_score`. Must match to
  `rtol = 1e-9`.
- AUROC vs `sklearn.metrics.roc_auc_score`. Must match to `rtol = 1e-9`.
- ECE vs hand-rolled bin-by-bin computation in the test.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]


def auprc(y_true: IntArray, y_score: FloatArray) -> float:
    """Average Precision (AUPRC).

    AP = Σ_n (R_n − R_{n−1}) · P_n, where the sum is over thresholds in
    decreasing order, `P_n` is precision at threshold `n`, `R_n` is recall.

    Cross-check: must match `sklearn.metrics.average_precision_score`. We
    implement it by delegating to sklearn — the function exists here to give
    the project ONE canonical metric entry-point with a stable signature
    (the rest of the codebase imports `from epispectra.stats.metrics import auprc`).

    Parameters
    ----------
    y_true:
        Shape `(n,)` binary labels in `{0, 1}`.
    y_score:
        Shape `(n,)` probability-of-positive-class scores.

    Returns
    -------
    float
        Average Precision in [0, 1].
    """
    from sklearn.metrics import average_precision_score

    y_true = np.asarray(y_true, dtype=np.int64)
    y_score = np.asarray(y_score, dtype=np.float64)
    if y_true.shape != y_score.shape:
        raise ValueError(f"shape mismatch: y_true={y_true.shape}, y_score={y_score.shape}")
    if len(np.unique(y_true)) < 2:
        # AP is undefined when all labels are one class
        return float("nan")
    return float(average_precision_score(y_true, y_score))


def auroc(y_true: IntArray, y_score: FloatArray) -> float:
    """Area Under the ROC Curve. Delegates to `sklearn.metrics.roc_auc_score`."""
    from sklearn.metrics import roc_auc_score

    y_true = np.asarray(y_true, dtype=np.int64)
    y_score = np.asarray(y_score, dtype=np.float64)
    if y_true.shape != y_score.shape:
        raise ValueError(f"shape mismatch: y_true={y_true.shape}, y_score={y_score.shape}")
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_score))


def expected_calibration_error(
    y_true: IntArray,
    y_prob: FloatArray,
    n_bins: int = 15,
) -> float:
    """Expected Calibration Error with equal-width confidence bins.

    Formula (Naeini et al. 2015):

        ECE = Σ_b (|B_b| / n) · |acc(B_b) − conf(B_b)|

    where bins `B_b` partition `[0, 1]` into `n_bins` equal-width intervals
    on predicted probability.

    Parameters
    ----------
    y_true:
        Shape `(n,)` binary labels in `{0, 1}`.
    y_prob:
        Shape `(n,)` predicted probability of class 1.
    n_bins:
        Number of equal-width bins on `[0, 1]`. Default 15 per `docs/v2_04 §4`.

    Returns
    -------
    float
        ECE in `[0, 1]`. 0 = perfectly calibrated; 1 = worst case.

    Notes
    -----
    - Empty bins contribute 0 to the sum (no samples → no error contribution).
    - "Accuracy in bin b" means: among samples whose predicted prob is in `B_b`,
      the fraction whose true label is 1 (NOT the fraction correctly classified;
      "correct" depends on a decision threshold, ECE is threshold-free).
    """
    y_true_float = np.asarray(y_true, dtype=np.float64)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    if y_true_float.shape != y_prob.shape:
        raise ValueError(f"shape mismatch: y_true={y_true_float.shape}, y_prob={y_prob.shape}")
    if n_bins < 1:
        raise ValueError(f"n_bins must be ≥ 1, got {n_bins}")
    n = len(y_true_float)
    if n == 0:
        return float("nan")

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    # Right edge inclusive on the last bin so prob == 1 is captured.
    total: float = 0.0
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        if b == n_bins - 1:
            in_bin = (y_prob >= lo) & (y_prob <= hi)
        else:
            in_bin = (y_prob >= lo) & (y_prob < hi)
        n_b = int(in_bin.sum())
        if n_b == 0:
            continue
        acc_b = float(y_true_float[in_bin].mean())
        conf_b = float(y_prob[in_bin].mean())
        total += (n_b / n) * abs(acc_b - conf_b)
    return total
