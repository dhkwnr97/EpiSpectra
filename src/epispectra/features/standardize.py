"""Per-modality z-score standardizer with P5 train-only fit guard.

Per `docs/v2_04 §1 P5`:

    Standardize per-modality (z-score) ONLY within the training fold;
    apply the saved mean/std to calibration and test folds to avoid
    information leakage.

This module enforces that contract structurally:
- `fit()` records the training fold ID it was fit on.
- `transform()` works regardless of fold (the saved (mean, std) is reused).
- `save()` / `load()` persist the fit so a downstream `transform()` call after
  the M3 ablation run produces byte-identical numbers.

§0.5: any unit conversion or scaling that creates train→test leakage is the
classic P5 antipattern. The `fit_fold_id` field is the audit trail.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import polars as pl

from epispectra.util.logging import get_logger

_LOG = get_logger(__name__)


class StandardizerNotFitError(RuntimeError):
    """Raised when `transform` is called before `fit`."""


class PerModalityStandardizer:
    """Per-modality z-score standardizer.

    Modality column naming convention: every AlphaGenome-derived column is
    prefixed with `ag_` (v0.3.3 Tier S: e.g.
    `ag__atac__<track>__center501__raw`). We fit one `(mean, std)` pair per
    such `raw` column and apply it identically at train / cal / test time.

    `__quantile` Tier S columns are pass-through (already scale-invariant in
    [-1, 1]), as are non-AG columns (DFT features, finemap__/gpw__/agw__
    outputs, graph features) — those are scale-stable feature definitions and
    LightGBM is invariant to monotone transforms anyway.

    Attributes
    ----------
    modality_col_prefix:
        Column prefix that marks a column for standardization.
    means, stds:
        Per-column `dict[str, float]`. Populated by `fit()`.
    fit_fold_id:
        The CV-fold ID this standardizer was fit on. Used by `p5_standardization_check`
        in M3 to verify fit-on-training-only.
    """

    __slots__ = ("fit_fold_id", "means", "modality_col_prefix", "stds")

    def __init__(self, modality_col_prefix: str = "ag_") -> None:
        self.modality_col_prefix: str = modality_col_prefix
        self.means: dict[str, float] = {}
        self.stds: dict[str, float] = {}
        self.fit_fold_id: int | None = None

    @property
    def is_fit(self) -> bool:
        return self.fit_fold_id is not None

    def _ag_columns(self, df: pl.DataFrame) -> list[str]:
        # v0.3.3: standardize Tier S `raw` columns (modality-scale-dependent),
        # but pass `quantile` columns through unchanged — they are already
        # scale-invariant in [-1, 1] (GnomAD-background rank), so z-scoring them
        # would destroy that calibrated meaning and is needless (and would also
        # re-introduce a train-fold fit where none is required, P5).
        return [
            c
            for c in df.columns
            if c.startswith(self.modality_col_prefix) and not c.endswith("__quantile")
        ]

    def fit(self, X_train: pl.DataFrame, fold_id: int) -> PerModalityStandardizer:
        """Compute per-column `(mean, std)` on the training fold.

        Parameters
        ----------
        X_train:
            Training-fold feature DataFrame.
        fold_id:
            Integer ID of the CV fold this data came from. Stored on the
            standardizer for the P5 audit (`stats/sanity.py::p5_standardization_check`).

        Raises
        ------
        ValueError
            If any AG column has zero variance (would yield division by zero
            on `transform`). The caller should drop such columns upstream.
        """
        ag_cols = self._ag_columns(X_train)
        if not ag_cols:
            _LOG.warning(
                "PerModalityStandardizer.fit: no columns with prefix %r in input",
                self.modality_col_prefix,
            )
        for col in ag_cols:
            arr = X_train[col].to_numpy().astype(np.float64)
            mu = float(np.nanmean(arr))
            sd = float(np.nanstd(arr))
            if sd == 0.0 or not np.isfinite(sd):
                raise ValueError(
                    f"PerModalityStandardizer.fit: column {col!r} has zero or "
                    "non-finite standard deviation; drop it before fitting."
                )
            self.means[col] = mu
            self.stds[col] = sd
        self.fit_fold_id = int(fold_id)
        _LOG.info(
            "PerModalityStandardizer fit: %d AG columns, fold_id=%d",
            len(self.means),
            self.fit_fold_id,
        )
        return self

    def transform(self, X: pl.DataFrame) -> pl.DataFrame:
        """Apply the stored z-score to every AG column present in `X`.

        Columns not seen at fit-time are passed through unchanged with a log
        warning (this happens if M5's `score()` produces a slightly different
        column set than the M3 training run).
        """
        if not self.is_fit:
            raise StandardizerNotFitError(
                "PerModalityStandardizer.transform called before fit(). "
                "Per P5, fit() must run on the training fold first."
            )
        exprs = []
        for col in X.columns:
            if col in self.means:
                mu = self.means[col]
                sd = self.stds[col]
                exprs.append(((pl.col(col) - mu) / sd).alias(col))
            else:
                # `__quantile` Tier S columns are intentionally not fit (scale-
                # invariant) — pass them through silently.  Any *other* ag_
                # column missing from the fit is a genuine schema mismatch worth
                # warning about.
                if col.startswith(self.modality_col_prefix) and not col.endswith("__quantile"):
                    _LOG.warning(
                        "PerModalityStandardizer.transform: unseen column %r — passed through",
                        col,
                    )
                exprs.append(pl.col(col))
        return X.select(exprs)

    def save(self, path: Path) -> Path:
        """Persist the (mean, std, fit_fold_id) state as JSON."""
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "modality_col_prefix": self.modality_col_prefix,
            "means": self.means,
            "stds": self.stds,
            "fit_fold_id": self.fit_fold_id,
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path) -> PerModalityStandardizer:
        """Reconstruct from a `save()` output."""
        raw = json.loads(path.read_text(encoding="utf-8"))
        obj = cls(modality_col_prefix=raw["modality_col_prefix"])
        obj.means = {k: float(v) for k, v in raw["means"].items()}
        obj.stds = {k: float(v) for k, v in raw["stds"].items()}
        obj.fit_fold_id = int(raw["fit_fold_id"]) if raw["fit_fold_id"] is not None else None
        return obj

    def __repr__(self) -> str:
        state = asdict  # silence "asdict not used" if dataclasses gets reintroduced
        _ = state
        return (
            f"PerModalityStandardizer("
            f"prefix={self.modality_col_prefix!r}, "
            f"n_cols={len(self.means)}, "
            f"fit_fold_id={self.fit_fold_id})"
        )
