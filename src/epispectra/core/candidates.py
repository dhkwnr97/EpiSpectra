"""Candidate selection per locus, the global lookup budget and the excluded-mass bound.

Candidates are the variants whose sequence scores are looked up. They are chosen from
the pass-1 posterior of each locus, which uses the local annotations only.
"""

import math
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from epispectra.core.posterior import credible_set

_BISECTIONS = 40


def select_candidates(
    alpha_pass1: NDArray[np.float64],
    coverage: float = 0.999,
    max_per_locus: int = 1000,
) -> NDArray[np.bool_]:
    """Boolean mask, in input order, of the candidate variants of one locus.

    The set is the credible set of ``alpha_pass1`` at level ``coverage``, cut to the
    ``max_per_locus`` variants with the largest ``alpha_pass1`` (ties go to the lower
    index). With the cap in force the covered mass is below ``coverage``.

    ``alpha_pass1`` may have one row for each of several effects of the locus,
    ``(effects, n)``: the set is then the union of the credible sets of the rows, and the
    cap keeps the variants with the largest ``alpha_pass1`` over the rows.
    """
    rows = np.atleast_2d(alpha_pass1)
    mask = np.zeros(rows.shape[1], dtype=np.bool_)
    for row in rows:
        mask |= credible_set(row, coverage)
    if int(mask.sum()) > max_per_locus:
        order = np.argsort(-rows.max(axis=0), kind="stable")
        mask[order[max_per_locus:]] = False
    return mask


def coverage_for_budget(
    alphas: Sequence[NDArray[np.float64]],
    coverage: float,
    max_per_locus: int,
    max_total: int,
) -> float:
    """Largest common coverage, up to ``coverage``, whose candidates number ``max_total`` at most.

    Returns ``coverage`` itself when it fits the budget, and otherwise bisects between 0
    and ``coverage``.

    The budget is a hard cap. Every non-empty locus keeps at least one candidate even at
    coverage 0, so ``ValueError`` is raised when ``max_total`` is below that minimum.
    """

    def total(level: float) -> int:
        return sum(int(select_candidates(a, level, max_per_locus).sum()) for a in alphas)

    if total(coverage) <= max_total:
        return coverage
    minimum = total(0.0)
    if minimum > max_total:
        raise ValueError(
            "the lookup budget is too small for the number of loci: "
            f"at least {minimum} lookups are needed, max_total is {max_total}"
        )
    low, high = 0.0, coverage
    for _ in range(_BISECTIONS):
        middle = 0.5 * (low + high)
        if total(middle) <= max_total:
            low = middle
        else:
            high = middle
    return low


def excluded_mass_bound(m_out: float, r: float) -> float:
    """Upper bound on the posterior mass of the variants outside the candidate set.

    ``m_out`` is the pass-1 mass outside the set and ``r`` the sum of the lookup
    weights: ``m_out * e^r / (m_out * e^r + 1 - m_out)``. An ``m_out`` that rounding
    has pushed outside [0, 1], as ``1 - alpha[mask].sum()`` can be, is clipped.
    """
    mass = min(max(float(m_out), 0.0), 1.0)
    inflated = mass * math.exp(r)
    return inflated / (inflated + 1.0 - mass)
