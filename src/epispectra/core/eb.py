"""Empirical Bayes estimation of the log-linear prior weights over many loci.

Locus ``l`` contributes ``logsumexp(s + log_bf) - logsumexp(s)`` to the marginal
log likelihood, where ``s = a @ theta`` and both sums run over the variants of the
locus. The sum over loci is not concave in ``theta``, so it is maximized from several
starting points under box constraints and a ridge penalty.

``theta`` vectors follow the order of ``LocusBatch.names``. Products with the
annotation matrix use ``einsum`` without BLAS, so that results do not depend on the
number of threads.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import OptimizeResult, minimize

from epispectra.core.theta import BOUNDS

_DISTINCT_OPTIMA = 1e-3
# Tighter than the scipy defaults, whose stopping error on a large likelihood can come
# close to _DISTINCT_OPTIMA.
_OPTIONS = {"ftol": 1e-12, "gtol": 1e-8}


@dataclass(frozen=True)
class LocusBatch:
    """Variants of several loci, stored contiguously locus by locus."""

    log_bf: NDArray[np.float64]  # (N,)
    a: NDArray[np.float64]  # (N, m), columns in the order of names
    offsets: NDArray[np.int64]  # (L + 1,), locus l = rows offsets[l]:offsets[l + 1]
    names: tuple[str, ...]

    def __post_init__(self) -> None:
        n_rows = len(self.log_bf)
        if self.a.shape != (n_rows, len(self.names)):
            raise ValueError(f"a has shape {self.a.shape}, expected {(n_rows, len(self.names))}")
        # An empty locus would silently corrupt the segment sums.
        if self.offsets[0] != 0 or self.offsets[-1] != n_rows or np.any(np.diff(self.offsets) <= 0):
            raise ValueError("offsets must increase strictly from 0 to the number of variants")

    @property
    def n_loci(self) -> int:
        return len(self.offsets) - 1


def start_offsets(sizes: NDArray[np.int64] | NDArray[np.bool_]) -> NDArray[np.int64]:
    """Where each part of the given size starts, and the total at the end.

    For a mask this is the number of chosen rows before each row.
    """
    return np.concatenate([np.zeros(1, dtype=np.int64), np.cumsum(sizes, dtype=np.int64)])


def concat_batches(batches: Sequence[LocusBatch]) -> tuple[LocusBatch, NDArray[np.int64]]:
    """Join batches with identical names; also return the batch index of every locus."""
    names = batches[0].names
    if any(batch.names != names for batch in batches):
        raise ValueError("all batches must have the same annotation names, in the same order")
    sizes = np.concatenate([np.diff(batch.offsets) for batch in batches])
    joined = LocusBatch(
        log_bf=np.concatenate([batch.log_bf for batch in batches]),
        a=np.concatenate([batch.a for batch in batches]),
        offsets=start_offsets(sizes),
        names=names,
    )
    groups = np.repeat(np.arange(len(batches), dtype=np.int64), [b.n_loci for b in batches])
    return joined, groups


def _segment_softmax(
    x: NDArray[np.float64],
    offsets: NDArray[np.int64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Per-locus ``logsumexp(x)`` (L,) and ``softmax(x)`` (N,)."""
    starts, sizes = offsets[:-1], np.diff(offsets)
    peak: NDArray[np.float64] = np.maximum.reduceat(x, starts)
    scaled = np.exp(x - np.repeat(peak, sizes))
    total: NDArray[np.float64] = np.add.reduceat(scaled, starts)
    return peak + np.log(total), scaled / np.repeat(total, sizes)


def loglik_and_grad(
    theta: NDArray[np.float64],
    batch: LocusBatch,
    weights: NDArray[np.float64] | None = None,
) -> tuple[float, NDArray[np.float64]]:
    """Marginal log likelihood without the penalty, and its gradient.

    ``weights`` (L,) multiplies the contribution of each locus. The gradient is the
    weighted sum over loci of the posterior mean annotation minus the prior mean one.
    """
    s = np.einsum("jm,m->j", batch.a, theta)
    log_z, posterior = _segment_softmax(s + batch.log_bf, batch.offsets)
    log_prior_z, prior = _segment_softmax(s, batch.offsets)
    per_locus = log_z - log_prior_z
    difference = posterior - prior
    if weights is not None:
        per_locus = per_locus * weights
        difference = difference * np.repeat(weights, np.diff(batch.offsets))
    gradient = np.einsum("j,jm->m", difference, batch.a)
    return float(per_locus.sum()), gradient


def mean_log_marginal(theta: NDArray[np.float64], batch: LocusBatch) -> float:
    """Marginal log likelihood per locus, without the penalty."""
    return loglik_and_grad(theta, batch)[0] / batch.n_loci


def log_marginals(theta: NDArray[np.float64], batch: LocusBatch) -> NDArray[np.float64]:
    """Marginal log likelihood (L,) of each locus, without the penalty.

    ``log(sum_j pi_j BF_j)`` from the normalized prior ``pi``, and not the difference of two
    ``logsumexp`` as in ``loglik_and_grad``: where the annotations of a locus do not differ,
    the value is then the same to the last bit for every ``theta``. A paired comparison of
    two priors would otherwise take rounding for a consistent difference.
    """
    starts, sizes = batch.offsets[:-1], np.diff(batch.offsets)
    _, prior = _segment_softmax(np.einsum("jm,m->j", batch.a, theta), batch.offsets)
    peak: NDArray[np.float64] = np.maximum.reduceat(batch.log_bf, starts)
    relative = np.exp(batch.log_bf - np.repeat(peak, sizes))
    return peak + np.log(np.add.reduceat(prior * relative, starts))


@dataclass(frozen=True)
class FitResult:
    """Best solution over the starting points."""

    theta: dict[str, float]  # free and fixed
    objective: float  # penalized log likelihood, the maximized quantity
    converged: bool  # of the run that gave theta
    multiple_optima: bool
    n_loci: int


def fit_theta(
    batch: LocusBatch,
    free: Sequence[str],
    fixed: Mapping[str, float],
    starts: Sequence[Mapping[str, float]],
    ridge_lambda: float = 1.0,
    weights: NDArray[np.float64] | None = None,
) -> FitResult:
    """Maximize ``loglik - ridge_lambda / 2 * sum(free ** 2)`` over the free weights.

    ``free`` and ``fixed`` must split ``batch.names`` between them. The free weights are
    constrained to ``BOUNDS``; each mapping of ``starts`` gives one starting point.
    ``multiple_optima`` is set when another converged run differs from the best one by
    more than 1e-3 in any weight.
    """
    if sorted([*free, *fixed]) != sorted(batch.names):
        raise ValueError(f"free and fixed must split the annotation names {batch.names}")
    columns = [batch.names.index(name) for name in free]
    full = np.array([fixed.get(name, 0.0) for name in batch.names], dtype=np.float64)

    def negative_objective(x: NDArray[np.float64]) -> tuple[float, NDArray[np.float64]]:
        theta = full.copy()
        theta[columns] = x
        value, gradient = loglik_and_grad(theta, batch, weights)
        penalty = 0.5 * ridge_lambda * float(np.sum(x * x))
        return penalty - value, ridge_lambda * x - gradient[columns]

    runs: list[OptimizeResult] = [
        minimize(
            negative_objective,
            np.array([start[name] for name in free], dtype=np.float64),
            method="L-BFGS-B",
            jac=True,
            bounds=[BOUNDS[name] for name in free],
            options=_OPTIONS,
        )
        for start in starts
    ]
    best = min(runs, key=lambda run: float(run.fun))
    multiple = any(
        run.success and np.max(np.abs(run.x - best.x)) > _DISTINCT_OPTIMA for run in runs
    )
    theta = {**fixed, **{name: float(value) for name, value in zip(free, best.x, strict=True)}}
    return FitResult(
        theta={name: theta[name] for name in batch.names},
        objective=-float(best.fun),
        converged=bool(best.success),
        multiple_optima=multiple,
        n_loci=batch.n_loci,
    )


def resample_counts(
    rng: np.random.Generator,
    n_loci: int,
    members: Sequence[NDArray[np.intp]] | None,
) -> NDArray[np.float64]:
    """How often each locus is drawn in one bootstrap replicate.

    With ``members`` (the locus indices of each group) the draw has two stages: groups
    with replacement, then loci with replacement within every drawn group.
    """
    if members is None:
        drawn = rng.integers(0, n_loci, n_loci)
    else:
        drawn = np.concatenate(
            [
                rng.choice(members[g], size=len(members[g]))
                for g in rng.integers(0, len(members), len(members))
            ]
        )
    return np.bincount(drawn, minlength=n_loci).astype(np.float64)


def bootstrap_theta(
    batch: LocusBatch,
    free: Sequence[str],
    fixed: Mapping[str, float],
    starts: Sequence[Mapping[str, float]],
    ridge_lambda: float = 1.0,
    n_boot: int = 200,
    seed: int = 20270101,
    groups: NDArray[np.int64] | None = None,
) -> NDArray[np.float64]:
    """Refit on resampled loci; return the free weights, shape ``(n_boot, len(free))``.

    ``groups`` (L,) labels the group of each locus and switches to the two-stage draw.
    """
    members: list[NDArray[np.intp]] | None = None
    if groups is not None:
        if len(groups) != batch.n_loci:
            raise ValueError(f"groups has length {len(groups)}, expected {batch.n_loci}")
        members = [np.flatnonzero(groups == label) for label in np.unique(groups)]
    rng = np.random.default_rng(seed)
    result = np.empty((n_boot, len(free)), dtype=np.float64)
    for b in range(n_boot):
        counts = resample_counts(rng, batch.n_loci, members)
        fit = fit_theta(batch, free, fixed, starts, ridge_lambda, weights=counts)
        result[b] = [fit.theta[name] for name in free]
    return result
