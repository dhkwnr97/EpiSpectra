"""A stand-in for ``susieR::susie_rss``, and a locus with two signals, for tests without R.

``standin_susie_rss`` is a minimal iterative Bayesian stepwise selection on (z, R, n) with
the signature of ``epispectra.susie.bridge.susie_rss``. It is not susieR: the prior variance
of an effect comes from a grid, and an effect with too little evidence gets a prior
variance of 0.
"""

import numpy as np
from numpy.typing import NDArray
from scipy.signal import lfilter
from scipy.special import logsumexp

from epispectra.susie.bridge import SusieFit

_VARIANCES = np.logspace(-6, 0, 61)
# The log Bayes factor of a whole effect, in nats, below which it has no signal.
_MIN_EVIDENCE = 3.0
_ITERATIONS = 100


def standin_susie_rss(
    z: NDArray[np.float64],
    r: NDArray[np.float32],
    n: int,
    prior_weights: NDArray[np.float64],
    n_effects: int = 10,
    *,
    mismatch: bool = False,
) -> SusieFit:
    m = z.size
    effects = min(n_effects, m)
    log_prior = np.log(prior_weights / prior_weights.sum())
    z = z * np.sqrt((n - 1) / (z**2 + n - 2))
    xty = np.sqrt(n - 1) * z
    correlation = r.astype(np.float64)
    s2 = 1.0 / (n - 1)
    effect_means = np.zeros((effects, m))
    lbf = np.zeros((effects, m))
    alpha = np.zeros((effects, m))
    variance = np.zeros(effects)
    converged = False
    for _ in range(_ITERATIONS):
        before = alpha.copy()
        for e in range(effects):
            others = effect_means.sum(axis=0) - effect_means[e]
            betahat = (xty - (n - 1) * (correlation @ others)) / (n - 1)
            grid = -0.5 * np.log1p(_VARIANCES / s2)[:, None] + 0.5 * betahat**2 / s2 * (
                _VARIANCES / (_VARIANCES + s2)
            )[:, None]
            evidence = np.asarray(logsumexp(grid + log_prior, axis=1), dtype=np.float64)
            best = int(np.argmax(evidence))
            found = evidence[best] >= _MIN_EVIDENCE
            variance[e] = _VARIANCES[best] if found else 0.0
            lbf[e] = grid[best] if found else 0.0
            weighted = lbf[e] + log_prior
            alpha[e] = np.exp(weighted - logsumexp(weighted))
            effect_means[e] = alpha[e] * variance[e] / (variance[e] + s2) * betahat
        if np.abs(alpha - before).max() < 1e-8:
            converged = True
            break
    return SusieFit(lbf.copy(), alpha.copy(), variance.copy(), converged, 0.0 if mismatch else None)


def two_signal_locus(
    n: int, m: int, seed: int
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.int64]]:
    """``(x, z, causal)``: standardized variants, marginal z and two causal columns.

    Neighbouring columns of ``x`` have a correlation near 0.5, and the two causal ones,
    far apart, nearly none. Each explains about 1.5% of the variance of the trait.
    """
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal((n, m))
    noise[:, 1:] *= np.sqrt(1.0 - 0.5**2)
    x = np.asarray(lfilter([1.0], [1.0, -0.5], noise, axis=1))
    x = (x - x.mean(axis=0)) / x.std(axis=0)
    causal = np.array([m // 4, 3 * m // 4])
    y = 0.125 * x[:, causal].sum(axis=1) + rng.standard_normal(n)
    correlation = x.T @ (y - y.mean()) / (n * y.std())
    z = correlation * np.sqrt((n - 2) / (1.0 - correlation**2))
    return x, z, causal


def uneven_prior_locus(
    n: int = 5000, m: int = 200, seed: int = 0
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.int64], NDArray[np.float64]]:
    """``(x, z, causal, score)``: ``two_signal_locus`` with a copy of each causal column next
    to it, and prior scores that give the pair weights near sqrt(double epsilon).

    The two columns of a pair cannot be told apart by the data, so their share of the effect
    is the ratio of their weights, which the constant of the later releases of susieR changes.
    """
    x, z, causal = two_signal_locus(n, m, seed)
    score = np.zeros(m)
    for column in causal:
        x[:, column + 1], z[column + 1] = x[:, column], z[column]
        score[column], score[column + 1] = -12.0, -14.0
    return x, z, causal, score


def formula_gap(lbf: NDArray[np.float64], score: NDArray[np.float64]) -> float:
    """The largest difference between the alpha of the two prior formulas of susieR."""
    weights = np.exp(score - np.asarray(logsumexp(score), dtype=np.float64))
    alphas = []
    for prior in (weights, weights + np.sqrt(np.finfo(np.float64).eps)):
        weighted = lbf + np.log(prior)
        alphas.append(np.exp(weighted - np.asarray(logsumexp(weighted, axis=1))[:, None]))
    return float(np.abs(alphas[0] - alphas[1]).max())
