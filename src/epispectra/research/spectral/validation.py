"""Permutation test for DFT feature F_1 (high-frequency power) — P3 mitigation.

Per `docs/v2_04 §1 P3`:

    Recompute F_1 on a random permutation of the bin order.
    If the permuted F_1 is not significantly smaller than the original
    (paired Wilcoxon across variants, p < 0.01), the signal is
    binning-artifact-driven, not real chromatin rhythm.

Acceptance criterion: drop F_1 from the feature set for that tissue if the
permutation test fails.

§0.5 cross-check: we use `scipy.stats.wilcoxon` as the independent paired
test. Our implementation computes the test statistic and p-value via that
function; we never re-derive it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, cast

import numpy as np
import numpy.typing as npt
from scipy import stats

from epispectra.research.spectral.features import compute_all_dft_features
from epispectra.util.logging import get_logger
from epispectra.util.seeds import SEED

_LOG = get_logger(__name__)

FloatArray = npt.NDArray[np.float64]


@dataclass(frozen=True)
class PermutationResult:
    """Outcome of the F_1 permutation test."""

    p_value: float
    n_variants: int
    n_permutations: int
    median_observed_F1: float
    median_permuted_F1: float
    decision: str  # "PASS" or "DROP_F1"


def permutation_test_f1(
    signals: list[FloatArray],
    n_permutations: int = 1000,
    k_star: int | None = None,
    boundary_bins: int = 50,
    p_threshold: float = 0.01,
    seed: int = SEED,
) -> PermutationResult:
    """Paired permutation test for F_1 (high-freq power).

    Procedure:
    1. For each signal `x_v`, compute the observed F_1.
    2. For each permutation, shuffle the bin order of every signal and
       recompute F_1. The per-permutation per-variant F_1 is averaged across
       permutations for stability.
    3. Paired Wilcoxon test (one-sided: alternative `observed > permuted`).

    Parameters
    ----------
    signals:
        List of length-N 1-D arrays (one per variant for a single tissue).
    n_permutations:
        Number of permutations per signal. Default 1000.
    k_star:
        High/low cutoff. Default `⌊N/4⌋`.
    boundary_bins:
        Boundary mask width.
    p_threshold:
        PASS criterion: `p_value < p_threshold`. Default `0.01` per P3.
    seed:
        RNG seed.

    Returns
    -------
    PermutationResult
        Frozen dataclass with p-value, decision, and medians for the manifest.

    Notes
    -----
    `scipy.stats.wilcoxon` with `alternative="greater"` tests
    `H_1 : median(observed − permuted) > 0`. A significant result means
    observed F_1 is reliably larger than the permuted baseline, i.e. real
    chromatin rhythm rather than binning artifact.
    """
    if not signals:
        raise ValueError("permutation_test_f1: empty signals list")

    rng = np.random.default_rng(seed)
    n_variants = len(signals)

    # Observed F_1 per variant
    observed_F1 = np.empty(n_variants, dtype=np.float64)
    for i, x in enumerate(signals):
        observed_F1[i] = compute_all_dft_features(x, k_star=k_star, boundary_bins=boundary_bins)[
            "F_1"
        ]

    # Permuted F_1: average across n_permutations for stability
    permuted_F1 = np.zeros(n_variants, dtype=np.float64)
    for _ in range(n_permutations):
        for i, x in enumerate(signals):
            shuffled = x.copy()
            rng.shuffle(shuffled)
            permuted_F1[i] += compute_all_dft_features(
                shuffled, k_star=k_star, boundary_bins=boundary_bins
            )["F_1"]
    permuted_F1 /= float(n_permutations)

    # Paired Wilcoxon (observed > permuted)
    if n_variants < 2:
        # Wilcoxon needs ≥ 1 non-zero diff; with 1 variant we degrade.
        p_value = 1.0
    else:
        diffs = observed_F1 - permuted_F1
        if not np.any(np.isfinite(diffs) & (diffs != 0.0)):
            p_value = 1.0
        else:
            result = cast(
                Any,
                stats.wilcoxon(
                    observed_F1,
                    permuted_F1,
                    alternative="greater",
                    zero_method="zsplit",
                ),
            )
            p_value = float(result.pvalue)

    decision = "PASS" if p_value < p_threshold else "DROP_F1"

    out = PermutationResult(
        p_value=p_value,
        n_variants=n_variants,
        n_permutations=n_permutations,
        median_observed_F1=float(np.median(observed_F1)),
        median_permuted_F1=float(np.median(permuted_F1)),
        decision=decision,
    )
    _LOG.info(
        "DFT F1 permutation test: n=%d, perms=%d, p=%.4g, decision=%s "
        "(median observed=%.4g, median permuted=%.4g)",
        out.n_variants,
        out.n_permutations,
        out.p_value,
        out.decision,
        out.median_observed_F1,
        out.median_permuted_F1,
    )
    return out
