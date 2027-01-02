"""Log-linear prior, per-locus posterior, evidence ledger and credible set.

Every function works on the variants of one locus, with rows already sorted by
(pos, ref, alt). The posterior is computed entirely on the log scale.
"""

from dataclasses import dataclass
from typing import cast

import numpy as np
from numpy.typing import NDArray
from scipy.special import logsumexp


def prior_score(a: NDArray[np.float64], theta: NDArray[np.float64]) -> NDArray[np.float64]:
    """Log prior score ``s = a @ theta`` from annotations ``a`` (n, m) and weights (m,).

    Written as the row sum of the ledger: BLAS can give identical rows different last bits.
    """
    result: NDArray[np.float64] = (a * theta).sum(axis=1)
    return result


def log_posterior(
    log_bf: NDArray[np.float64],
    s: NDArray[np.float64],
) -> tuple[NDArray[np.float64], float]:
    """Return ``(log_alpha, log_z)`` for one locus.

    ``log_alpha = s + log_bf - log_z`` with ``log_z = logsumexp(s + log_bf)``.
    """
    unnormalized = s + log_bf
    log_z = float(cast(np.float64, logsumexp(unnormalized)))
    return unnormalized - log_z, log_z


def credible_set(alpha: NDArray[np.float64], level: float = 0.95) -> NDArray[np.bool_]:
    """Boolean mask, in input order, of the smallest set whose ``alpha`` sum reaches ``level``.

    Variants are taken by decreasing ``alpha``; ties go to the lower index. The sum
    is compared with a tolerance of 1e-12 to absorb rounding.
    """
    order = np.argsort(-alpha, kind="stable")
    size = int(np.searchsorted(np.cumsum(alpha[order]), level - 1e-12)) + 1
    mask = np.zeros(alpha.shape, dtype=np.bool_)
    mask[order[:size]] = True
    return mask


@dataclass(frozen=True)
class Ledger:
    """Decomposition of each variant's log posterior into its evidence terms."""

    log_bf: NDArray[np.float64]  # (n,)
    contrib: NDArray[np.float64]  # (n, m), contrib[j, m] = theta[m] * a[j, m]
    log_z: float
    log_alpha: NDArray[np.float64]  # (n,)

    def residual(self) -> NDArray[np.float64]:
        """Per-variant error ``|log_bf + contrib.sum(1) - log_z - log_alpha|``."""
        total = self.log_bf + self.contrib.sum(axis=1) - self.log_z
        result: NDArray[np.float64] = np.abs(total - self.log_alpha)
        return result


def make_ledger(
    log_bf: NDArray[np.float64],
    a: NDArray[np.float64],
    theta: NDArray[np.float64],
) -> Ledger:
    """Build the ledger of one locus from Bayes factors, annotations and weights."""
    contrib = a * theta
    log_alpha, log_z = log_posterior(log_bf, contrib.sum(axis=1))
    return Ledger(log_bf=log_bf, contrib=contrib, log_z=log_z, log_alpha=log_alpha)
