"""Diagnostics of one locus: how far its posterior rests on the prior, W and the weights."""

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from epispectra.core.abf import log_abf
from epispectra.core.posterior import prior_score
from epispectra.core.theta import Theta

W_FACTORS = (0.25, 4.0)
THETA_FACTORS = (0.5, 2.0)


def prior_dominated(
    alpha: NDArray[np.float64], alpha_uniform: NDArray[np.float64]
) -> NDArray[np.bool_]:
    """Variants with ``alpha`` of at least 0.5 that have less than 0.05 without the prior."""
    return (alpha_uniform < 0.05) & (alpha >= 0.5)


def close_competitor(alpha: NDArray[np.float64]) -> NDArray[np.bool_]:
    """Variants whose next-ranked variant has at least half of their ``alpha``.

    Equal values are ranked by index, and the last variant has no competitor.
    """
    order = np.argsort(-alpha, kind="stable")
    ranked = alpha[order]
    result = np.zeros(alpha.shape, dtype=np.bool_)
    result[order[:-1]] = ranked[1:] >= 0.5 * ranked[:-1]
    return result


def top_stable_under_w(
    z: NDArray[np.float64],
    v: NDArray[np.float64],
    s: NDArray[np.float64],
    w: float,
    factors: Sequence[float] = W_FACTORS,
) -> bool:
    """Whether the top variant stays the same when W is multiplied by each factor.

    ``s`` is the log prior score. Of equal variants the one with the lower index is on top.
    """

    def top(variance: float) -> int:
        return int(np.argmax(log_abf(z, v, variance) + s))

    base = top(w)
    return all(top(w * factor) == base for factor in factors)


def top_stable_under_theta(
    log_bf: NDArray[np.float64],
    a: NDArray[np.float64],
    theta: Theta,
    factors: Sequence[float] = THETA_FACTORS,
) -> bool:
    """Whether the top variant stays the same when all weights are multiplied by each factor.

    ``a`` has the columns of ``ANNOTATIONS``. A scaled weight is clipped to its bounds.
    Of equal variants the one with the lower index is on top.
    """

    def top(weights: Theta) -> int:
        return int(np.argmax(log_bf + prior_score(a, weights.vector())))

    base = top(theta)
    return all(top(theta.scaled(factor)) == base for factor in factors)
