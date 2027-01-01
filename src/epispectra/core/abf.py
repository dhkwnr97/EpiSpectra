"""Wakefield approximate Bayes factor and the approximate variance of the estimated effect.

All quantities are computed on the log scale. ``log_abf`` never exponentiates, so it stays
finite for large |z|.
"""

from typing import Literal

import numpy as np
from numpy.typing import NDArray

TraitType = Literal["case_control", "quantitative"]


def default_w(trait_type: TraitType) -> float:
    """Return the default prior variance W on the effect size scale for a trait type."""
    return 0.04 if trait_type == "case_control" else 0.0225


def approx_variance(
    n_total: float,
    eaf: NDArray[np.float64],
    trait_type: TraitType,
    case_fraction: float | None = None,
) -> NDArray[np.float64]:
    """Approximate sampling variance of the per-allele effect estimate for each variant.

    Quantitative traits: ``1 / (2 N p (1 - p))``.
    Case-control traits: ``1 / (2 N phi (1 - phi) p (1 - p))`` with ``phi = case_fraction``.
    """
    maf_term = eaf * (1.0 - eaf)
    if trait_type == "case_control":
        if case_fraction is None:
            raise ValueError("case_fraction is required for case_control traits")
        return 1.0 / (2.0 * n_total * case_fraction * (1.0 - case_fraction) * maf_term)
    return 1.0 / (2.0 * n_total * maf_term)


def log_abf(
    z: NDArray[np.float64],
    v: NDArray[np.float64],
    w: float,
) -> NDArray[np.float64]:
    """Log Wakefield approximate Bayes factor for each variant.

    ``log ABF = 0.5 * log(v / (v + w)) + 0.5 * z**2 * w / (v + w)``, where ``z`` is the
    z-score, ``v`` the approximate variance and ``w`` the prior variance of the effect.
    """
    shrink = w / (v + w)
    result: NDArray[np.float64] = 0.5 * np.log(v / (v + w)) + 0.5 * z * z * shrink
    return result
