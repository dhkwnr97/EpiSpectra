r"""Mondrian split conformal classifier — per-group (per-tissue) quantile.

Authoritative algorithm (`docs/v2_04 §1 P1`):

    For each group g, with calibration scores {s_i : i ∈ g}:

        q̂_g = ⌈ (n_{cal,g} + 1) · (1 - α) ⌉ / n_{cal,g}  -th order statistic of {s_i}

    Prediction set: C(X) = { y : 1 - f̂(X)[y] ≤ q̂_{g(X)} }

Why the `+1`: this is the standard finite-sample correction (Vovk 2005;
Angelopoulos & Bates 2021) that makes the marginal-coverage guarantee
`P(Y ∈ C(X)) ≥ 1 - α` hold for ANY finite calibration size, not just
asymptotically.

The numpy quantile computation: we use `np.quantile` with `method="higher"`
to match the ceiling convention. We verify this against an explicit
order-statistic computation in `tests/test_mondrian_quantile.py`.

§0.5 reference cross-check:
- Mondrian quantile vs explicit `np.sort(scores)[ceil_index - 1]`.
- Prediction-set coverage on synthetic data with known per-group α matches
  the empirical rate to within 2 standard errors over 5000 calibration points.

Minimum group size `n_cal_min = 200` (P1). `fit` raises if any group has
fewer calibration points than this floor.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from epispectra.conformal.scores import nonconformity_score_classification
from epispectra.util.logging import get_logger

_LOG = get_logger(__name__)

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]
ObjectArray = npt.NDArray[Any]


@dataclass(frozen=True)
class MondrianFitReport:
    """Diagnostics from `MondrianConformalClassifier.fit`."""

    alpha: float
    group_sizes: dict[str, int]
    group_quantiles: dict[str, float]
    n_classes: int


def _mondrian_quantile_finite_sample(scores: FloatArray, alpha: float) -> float:
    r"""The `(n+1)(1-α)` / `n` finite-sample quantile of `scores`.

    Concretely: with `n = len(scores)`, the quantile is
    `np.sort(scores)[k - 1]` where
    `k = ceil((n + 1) · (1 - α))` (1-indexed), clipped to `[1, n]`.

    Returns +∞ for empty scores (the convention: no calibration → no
    information → prediction set must cover all classes). Callers should
    upstream-guard against empty groups via `n_cal_min`.

    `alpha` must be in `(0, 1)`.
    """
    n = len(scores)
    if n == 0:
        return float("inf")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    sorted_scores = np.sort(scores)
    # `k = ceil((n+1)(1-α))`, then clip to [1, n]
    k = int(np.ceil((n + 1) * (1.0 - alpha)))
    k = max(k, 1)
    if k > n:
        # Coverage requested exceeds what finite n can certify; return the max
        # score so the prediction set is the full label space.
        return float(sorted_scores[-1])
    return float(sorted_scores[k - 1])


class PredictionSetList(list[set[int]]):
    @property
    def shape(self) -> tuple[int]:
        return (len(self),)


class MondrianConformalClassifier:
    r"""Per-tissue conformal classifier with finite-sample marginal coverage.

    Parameters
    ----------
    alpha:
        Target miscoverage rate. Default `0.10` per
        `docs/v2_04 §2 MAPIE α`. Coverage guarantee is `≥ 1 - α`.
    n_cal_min:
        Minimum calibration size per group. Default `200` per
        `docs/v2_04 §1 P1`. `fit` raises if any group is below this floor.

    Attributes (populated by `fit`):
        - `quantiles_`: `dict[str, float]` group → q̂_g
        - `n_classes_`: int
        - `group_sizes_`: `dict[str, int]`

    Usage
    -----
    >>> clf = MondrianConformalClassifier(alpha=0.10)
    >>> clf.fit(probs_cal=cal_probs, y_cal=cal_y, groups_cal=cal_tissues)
    >>> pred_sets = clf.predict_set(probs_test, groups_test)
    """

    __slots__ = (
        "alpha",
        "group_sizes_",
        "n_cal_min",
        "n_classes_",
        "quantiles_",
    )

    def __init__(self, alpha: float = 0.10, n_cal_min: int = 200) -> None:
        if not (0.0 < alpha < 1.0):
            raise ValueError(f"alpha must be in (0, 1), got {alpha}")
        if n_cal_min < 1:
            raise ValueError(f"n_cal_min must be ≥ 1, got {n_cal_min}")
        self.alpha: float = alpha
        self.n_cal_min: int = n_cal_min
        self.quantiles_: dict[str, float] = {}
        self.n_classes_: int = 0
        self.group_sizes_: dict[str, int] = {}

    @property
    def is_fit(self) -> bool:
        return bool(self.quantiles_)

    def fit(
        self,
        probs_cal: FloatArray,
        y_cal: IntArray,
        groups_cal: ObjectArray,
    ) -> MondrianConformalClassifier:
        """Compute the per-group calibration quantile `q̂_g`.

        Parameters
        ----------
        probs_cal:
            Shape `(n_cal, n_classes)` calibration-fold predicted probabilities.
        y_cal:
            Shape `(n_cal,)` true labels (integer-coded).
        groups_cal:
            Shape `(n_cal,)` group label per sample (e.g. tissue string).
        """
        probs_cal = np.asarray(probs_cal, dtype=np.float64)
        y_cal = np.asarray(y_cal, dtype=np.int64)
        groups_cal = np.asarray(groups_cal)

        if probs_cal.shape[0] != y_cal.shape[0] or probs_cal.shape[0] != groups_cal.shape[0]:
            raise ValueError(
                f"shape mismatch: probs={probs_cal.shape}, y={y_cal.shape}, "
                f"groups={groups_cal.shape}"
            )

        scores = nonconformity_score_classification(probs_cal, y_cal)

        quantiles: dict[str, float] = {}
        sizes: dict[str, int] = {}
        unique_groups, inverse = np.unique(groups_cal, return_inverse=True)
        for g_idx, g_label in enumerate(unique_groups):
            mask = inverse == g_idx
            n_g = int(mask.sum())
            sizes[str(g_label)] = n_g
            if n_g < self.n_cal_min:
                raise ValueError(
                    f"Mondrian group {g_label!r}: n_cal,g = {n_g} < "
                    f"n_cal_min = {self.n_cal_min} (docs/v2_04 §1 P1). "
                    "Expand the holdout to chr8 + chr18 + chr22 per D3.4, or "
                    "merge under-represented groups upstream."
                )
            quantiles[str(g_label)] = _mondrian_quantile_finite_sample(
                scores[mask],
                self.alpha,
            )
        self.quantiles_ = quantiles
        self.group_sizes_ = sizes
        self.n_classes_ = int(probs_cal.shape[1])

        _LOG.info(
            "Mondrian CP fit: alpha=%.3g, n_groups=%d, min_n_g=%d, max_n_g=%d, "
            "q̂_g range=[%.4g, %.4g]",
            self.alpha,
            len(quantiles),
            min(sizes.values()),
            max(sizes.values()),
            min(quantiles.values()),
            max(quantiles.values()),
        )
        return self

    def predict_set(
        self,
        probs_test: FloatArray,
        groups_test: ObjectArray,
    ) -> PredictionSetList:
        r"""Return per-test-point prediction sets.

        `C(X_i) = { y : 1 - f̂(X_i)[y] ≤ q̂_{g(X_i)} }`

        Parameters
        ----------
        probs_test:
            Shape `(n_test, n_classes)`.
        groups_test:
            Shape `(n_test,)` group labels. Each must be a key of `self.quantiles_`.

        Returns
        -------
        list[set[int]]
            Length `n_test`. Each entry is the prediction set as a set of
            class indices.

        Raises
        ------
        RuntimeError
            If `fit` has not been called.
        KeyError
            If a test sample's group was not seen at fit time.
        """
        if not self.is_fit:
            raise RuntimeError("MondrianConformalClassifier.predict_set called before fit().")
        probs_test = np.asarray(probs_test, dtype=np.float64)
        groups_test = np.asarray(groups_test)
        if probs_test.shape[0] != groups_test.shape[0]:
            raise ValueError(
                f"shape mismatch: probs={probs_test.shape}, groups={groups_test.shape}"
            )
        if probs_test.shape[1] != self.n_classes_:
            raise ValueError(
                f"probs_test has {probs_test.shape[1]} classes, "
                f"but fit was done with {self.n_classes_} classes"
            )

        out: PredictionSetList = PredictionSetList()

        for i in range(probs_test.shape[0]):
            g = str(groups_test[i])
            if g not in self.quantiles_:
                raise KeyError(
                    f"test group {g!r} unseen at fit time; known groups: {sorted(self.quantiles_)}"
                )

            q_g = self.quantiles_[g]
            # 1 - f̂[y] ≤ q_g  ⇔  f̂[y] ≥ 1 - q_g
            threshold = 1.0 - q_g
            labels = {int(y) for y in np.where(probs_test[i] >= threshold)[0]}
            out.append(labels)
        return out

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "alpha": self.alpha,
            "n_cal_min": self.n_cal_min,
            "n_classes_": self.n_classes_,
            "quantiles_": self.quantiles_,
            "group_sizes_": self.group_sizes_,
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path) -> MondrianConformalClassifier:
        raw = json.loads(path.read_text(encoding="utf-8"))
        obj = cls(alpha=float(raw["alpha"]), n_cal_min=int(raw["n_cal_min"]))
        obj.n_classes_ = int(raw["n_classes_"])
        obj.quantiles_ = {str(k): float(v) for k, v in raw["quantiles_"].items()}
        obj.group_sizes_ = {str(k): int(v) for k, v in raw["group_sizes_"].items()}
        return obj
