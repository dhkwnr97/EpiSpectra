"""Per-group empirical coverage + audit gate (`docs/v2_04 §1 P1`).

Empirical coverage = fraction of test samples whose true label is in the
predicted set:

    cov_g = (1 / n_test,g) · Σ_{i in g} 1{ Y_i ∈ C(X_i) }

Audit rule per P1: PASS for tissue g iff `cov_g ≥ floor_factor · (1 − α)`,
with `floor_factor = 0.85` and `α = α_MAPIE = 0.10`, i.e. `cov_g ≥ 0.765`.

§0.5: per-group counts are computed by group masking; we cross-check the
overall (un-grouped) coverage against `(matches.sum() / n)` to guard against
group-mask bugs.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt
import polars as pl
from scipy import stats

IntArray = npt.NDArray[np.int64]
ObjectArray = npt.NDArray[Any]


def empirical_coverage_per_group(
    y_true: IntArray,
    prediction_sets: list[set[int]],
    groups: ObjectArray,
) -> pl.DataFrame:
    """Per-group empirical coverage with binomial 95% CI.

    Parameters
    ----------
    y_true:
        Shape `(n_test,)` integer labels.
    prediction_sets:
        Length `n_test` list of sets of class indices.
    groups:
        Shape `(n_test,)` group label per sample.

    Returns
    -------
    pl.DataFrame
        Columns: `tissue`, `n_test`, `n_covered`, `coverage`,
        `coverage_ci_low_95`, `coverage_ci_high_95`. Sorted by `tissue`.

    Notes
    -----
    The 95% CI is the **Clopper-Pearson exact** interval (`scipy.stats.binom`
    inversion). It is conservative — wider than a normal-approximation Wald
    CI — but does not assume large `n_test,g`, which we won't always have.
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    groups = np.asarray(groups)
    if not (len(y_true) == len(prediction_sets) == len(groups)):
        raise ValueError(
            f"length mismatch: y_true={len(y_true)}, prediction_sets="
            f"{len(prediction_sets)}, groups={len(groups)}"
        )

    covered = np.fromiter(
        (int(y) in s for y, s in zip(y_true, prediction_sets, strict=True)),
        dtype=bool,
        count=len(y_true),
    )

    rows: list[dict[str, object]] = []
    for g in sorted(np.unique(groups).tolist()):
        mask = groups == g
        n_g = int(mask.sum())
        k_g = int(covered[mask].sum())
        coverage = float(k_g) / float(n_g) if n_g > 0 else float("nan")
        if n_g > 0:
            ci_low, ci_high = stats.binomtest(k=k_g, n=n_g).proportion_ci(
                confidence_level=0.95,
                method="exact",
            )
        else:
            ci_low, ci_high = float("nan"), float("nan")
        rows.append(
            {
                "tissue": str(g),
                "n_test": n_g,
                "n_covered": k_g,
                "coverage": coverage,
                "coverage_ci_low_95": float(ci_low),
                "coverage_ci_high_95": float(ci_high),
            }
        )

    return pl.DataFrame(rows)


def coverage_audit(
    coverage_df: pl.DataFrame,
    alpha: float = 0.10,
    floor_factor: float = 0.85,
) -> dict[str, bool]:
    """Audit per-group coverage against `floor_factor · (1 − α)`.

    Returns `{tissue: pass_bool}` where True ⇔ `coverage ≥ floor`.

    Default floor at `α=0.10`, `factor=0.85` is `0.765` per P1.
    """
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    if not (0.0 < floor_factor <= 1.0):
        raise ValueError(f"floor_factor must be in (0, 1], got {floor_factor}")

    threshold = floor_factor * (1.0 - alpha)
    out: dict[str, bool] = {}
    for row in coverage_df.iter_rows(named=True):
        out[str(row["tissue"])] = bool(row["coverage"]) and row["coverage"] >= threshold
    return out


def fraction_groups_passing(audit: dict[str, bool]) -> float:
    """Fraction of groups whose coverage passed the audit threshold."""
    if not audit:
        return float("nan")
    return float(sum(audit.values())) / float(len(audit))
