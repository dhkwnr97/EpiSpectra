"""Paired ΔAUPRC contrasts + Bonferroni correction.

For each contrast `A0 vs A_k`, k ∈ {1, 2, 3, 4, 5}:
- Compute per-fold differences `d_k = AUPRC(A0)[k] − AUPRC(A_k)[k]`.
- Paired bootstrap CI on `mean(d_k)`.
- One-sided permutation-free p-value via the bootstrap distribution
  (the fraction of bootstrap means that are ≤ 0).
- Bonferroni-correct the 5 p-values across the matrix.

Per `docs/v2_06 §2.2`:

    Paired comparisons across folds (A0 vs A_k on identical folds),
    not unpaired t-tests.
    Multiple-testing correction across the 5 ablation contrasts (Bonferroni).

§0.5 reference cross-check:
- `bonferroni_correct` is tested against `statsmodels.stats.multitest.multipletests(method="bonferroni")`.
- Paired bootstrap delta uses `stats.bootstrap.paired_bootstrap_delta_perfold`
  which was itself cross-checked in M3.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import polars as pl

from epispectra.ablation.matrix import CONTRAST_IDS
from epispectra.ablation.runner import AblationResult
from epispectra.stats.bootstrap import paired_bootstrap_delta_perfold

FloatArray = npt.NDArray[np.float64]


@dataclass(frozen=True)
class ContrastRow:
    """One row of the contrast table."""

    contrast: str  # e.g. "A0 vs A2"
    config_id: str  # e.g. "A2"
    delta_mean: float  # mean(A0_fold − A_k_fold)
    ci_low_95: float
    ci_high_95: float
    p_value_one_sided: float  # bootstrap H_1: delta > 0
    p_value_bonferroni: float  # Bonferroni-corrected p-value
    n_folds: int


def bonferroni_correct(
    p_values: FloatArray,
    n_contrasts: int | None = None,
) -> FloatArray:
    """Bonferroni multiple-testing correction.

    Formula (per `docs/v2_06 §2.2`, restated):

        p_corrected_i = min(p_raw_i · n_contrasts, 1.0)

    Parameters
    ----------
    p_values:
        Shape `(K,)` raw p-values in `[0, 1]`.
    n_contrasts:
        Number of contrasts. Default: `len(p_values)`. Overridden when the
        family of tests is larger than the input vector (e.g. multi-dim
        ablation table with some cells skipped).

    Returns
    -------
    np.ndarray
        Same shape as input, dtype `float64`.

    Notes
    -----
    Cross-check: `statsmodels.stats.multitest.multipletests(pvals, method="bonferroni")[1]`
    returns the same values to float64 precision. We rely on the test for that
    parity rather than depending on statsmodels at runtime.
    """
    p = np.asarray(p_values, dtype=np.float64)
    if p.ndim != 1:
        raise ValueError(f"p_values must be 1-D, got shape {p.shape}")
    if np.any((p < 0.0) | (p > 1.0)):
        raise ValueError(f"p_values must lie in [0, 1]; min={p.min()}, max={p.max()}")
    n = int(n_contrasts) if n_contrasts is not None else int(p.size)
    if n < 1:
        raise ValueError(f"n_contrasts must be ≥ 1, got {n}")
    return np.minimum(p * float(n), 1.0)


def _one_sided_bootstrap_p_value(
    delta_per_fold: FloatArray,
    n_boot: int = 2000,
    seed: int = 42,
) -> float:
    """One-sided bootstrap p-value testing H_1: E[delta] > 0.

    Procedure:
    1. Resample folds with replacement `n_boot` times.
    2. For each resample, compute mean(delta).
    3. p_value = (#resamples whose mean ≤ 0) / n_boot.

    This is the **bootstrap version** of a sign-test on the mean of per-fold
    differences. With 5 folds it has low resolution (smallest observable
    p_value ≈ 1/n_boot at large n_boot), but at our matrix size (5 folds × 5
    contrasts) it's sufficient for Bonferroni-corrected detection of effects
    that show consistent positive ΔAUPRC across all folds.
    """
    d = np.asarray(delta_per_fold, dtype=np.float64)
    if d.size < 2:
        return 1.0
    rng = np.random.default_rng(seed)
    K = d.size
    le_zero = 0
    for _ in range(n_boot):
        idx = rng.integers(0, K, size=K)
        if float(d[idx].mean()) <= 0.0:
            le_zero += 1
    p = (le_zero + 1) / (n_boot + 1)  # add-one smoothing (avoids p = 0)
    return float(p)


def paired_delta_auprc(
    a0: AblationResult,
    ak: AblationResult,
    *,
    n_boot: int = 2000,
    confidence_level: float = 0.95,
    seed: int = 42,
) -> tuple[float, float, float, float]:
    """Paired (A0, A_k) ΔAUPRC: (delta_mean, ci_low, ci_high, p_value_one_sided).

    Folds must align between `a0` and `ak` (same `n_folds`, same indices); the
    runner produces this by construction.
    """
    a = a0.fold_auprc
    b = ak.fold_auprc
    if a.shape != b.shape:
        raise ValueError(f"fold count mismatch: A0={a.shape}, {ak.config_id}={b.shape}")
    if a.size < 2:
        raise ValueError("need at least 2 folds for paired bootstrap")

    delta, ci_lo, ci_hi = paired_bootstrap_delta_perfold(
        a,
        b,
        n_boot=n_boot,
        confidence_level=confidence_level,
        seed=seed,
    )
    p = _one_sided_bootstrap_p_value(a - b, n_boot=n_boot, seed=seed + 1)
    return delta, ci_lo, ci_hi, p


def build_contrast_table(
    results: dict[str, AblationResult],
    contrast_ids: tuple[str, ...] = CONTRAST_IDS,
    n_boot: int = 2000,
    seed: int = 42,
) -> pl.DataFrame:
    """One ContrastRow per (A0, A_k) pair, with Bonferroni-corrected p-values.

    Parameters
    ----------
    results:
        Output of `run_full_matrix`. Must contain `"A0"` and every key in
        `contrast_ids`.
    contrast_ids:
        Iterable of A_k IDs to contrast against A0. Default = `CONTRAST_IDS`
        (`("A1", "A2", "A3", "A4", "A5")`).
    n_boot, seed:
        Bootstrap knobs.

    Returns
    -------
    pl.DataFrame
        Columns: `contrast`, `config_id`, `delta_mean`, `ci_low_95`,
        `ci_high_95`, `p_value_one_sided`, `p_value_bonferroni`, `n_folds`.

    Notes
    -----
    Configs that returned an error (`AblationResult.error != None`) are
    skipped with a row containing NaN p-values. Bonferroni is computed over
    the SURVIVING contrasts only — this matches the convention of "tests
    actually performed" rather than penalizing for failed runs.
    """
    if "A0" not in results:
        raise KeyError("results must contain A0 (the reference configuration)")
    a0 = results["A0"]
    if a0.error is not None or a0.n_folds < 2:
        raise ValueError(f"A0 unusable: error={a0.error}, n_folds={a0.n_folds}")

    raw_rows: list[ContrastRow] = []
    raw_pvalues: list[float] = []
    raw_indices: list[int] = []

    for k_id in contrast_ids:
        if k_id not in results:
            continue
        ak = results[k_id]
        if ak.error is not None or ak.n_folds != a0.n_folds:
            raw_rows.append(
                ContrastRow(
                    contrast=f"A0 vs {k_id}",
                    config_id=k_id,
                    delta_mean=float("nan"),
                    ci_low_95=float("nan"),
                    ci_high_95=float("nan"),
                    p_value_one_sided=float("nan"),
                    p_value_bonferroni=float("nan"),
                    n_folds=ak.n_folds,
                )
            )
            continue
        delta, lo, hi, p = paired_delta_auprc(
            a0,
            ak,
            n_boot=n_boot,
            seed=seed,
        )
        raw_rows.append(
            ContrastRow(
                contrast=f"A0 vs {k_id}",
                config_id=k_id,
                delta_mean=delta,
                ci_low_95=lo,
                ci_high_95=hi,
                p_value_one_sided=p,
                p_value_bonferroni=float("nan"),  # filled below
                n_folds=ak.n_folds,
            )
        )
        raw_pvalues.append(p)
        raw_indices.append(len(raw_rows) - 1)

    # Bonferroni across surviving contrasts only.
    if raw_pvalues:
        corrected = bonferroni_correct(np.asarray(raw_pvalues), n_contrasts=len(raw_pvalues))
        for slot, p_c in zip(raw_indices, corrected, strict=True):
            r = raw_rows[slot]
            raw_rows[slot] = ContrastRow(
                contrast=r.contrast,
                config_id=r.config_id,
                delta_mean=r.delta_mean,
                ci_low_95=r.ci_low_95,
                ci_high_95=r.ci_high_95,
                p_value_one_sided=r.p_value_one_sided,
                p_value_bonferroni=float(p_c),
                n_folds=r.n_folds,
            )

    return pl.DataFrame(
        [
            {
                "contrast": r.contrast,
                "config_id": r.config_id,
                "delta_mean": r.delta_mean,
                "ci_low_95": r.ci_low_95,
                "ci_high_95": r.ci_high_95,
                "p_value_one_sided": r.p_value_one_sided,
                "p_value_bonferroni": r.p_value_bonferroni,
                "n_folds": r.n_folds,
            }
            for r in raw_rows
        ]
    )


def acceptance_decision(
    contrast_df: pl.DataFrame,
    threshold_delta: float = 0.01,
    threshold_p_bonferroni: float = 0.05,
) -> dict[str, str]:
    """Apply the §2.1 acceptance / §6 decision rules to the contrast table.

    Per `docs/v2_06`:
    - A2, A3, A4 each ΔAUPRC ≤ −1 pp with Bonferroni-corrected p < 0.05
      → spectral-trinity claim supported.
    - If any contrast contributes < 1 pp → reframe per `docs/v2_06 §6`.

    NOTE on sign: the contrasts are computed as `A0 − A_k`. A LARGE POSITIVE
    delta means A0 BEATS A_k by that much — i.e., removing the lens hurts.
    The blueprint phrases the same idea as "ΔAUPRC vs A0 ≤ −1 pp" (where
    delta is A_k − A0). We just translate: positive `delta_mean ≥ 0.01`
    here ↔ `(A_k − A0) ≤ −0.01` in the blueprint's sign.
    """
    out: dict[str, str] = {}
    for row in contrast_df.iter_rows(named=True):
        cid = str(row["config_id"])
        d = float(row["delta_mean"])
        p = float(row["p_value_bonferroni"])
        if np.isnan(d) or np.isnan(p):
            out[cid] = "SKIP (run failure)"
        elif d >= threshold_delta and p < threshold_p_bonferroni:
            out[cid] = "PASS (lens contributes)"
        elif d < threshold_delta and p < threshold_p_bonferroni:
            out[cid] = "REFRAME (significant but small effect)"
        else:
            out[cid] = "FAIL TO REJECT (no significant contribution)"
    return out
