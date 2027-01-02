"""The empirical Bayes estimate of the prior weights from the loci of a run, mode "eb".

The local weights are estimated on every variant of the locus windows with the local
annotations only, as in the panel fit. On the candidates alone the estimate would be
biased towards depletion: the candidates are chosen by the frozen prior, so that
annotated variants are over-represented among them.

Lookup scores exist for the candidates only. Estimating the lookup weights, which is
optional, is therefore a second step with that bias, and its result is approximate.
"""

import dataclasses
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise
from typing import Any, Literal

import numpy as np
import polars as pl
from numpy.typing import NDArray
from scipy.special import stdtr

from epispectra.config import PriorConfig
from epispectra.core.candidates import excluded_mass_bound
from epispectra.core.eb import (
    FitResult,
    LocusBatch,
    fit_theta,
    log_marginals,
    resample_counts,
    start_offsets,
)
from epispectra.core.posterior import log_posterior, prior_score
from epispectra.core.theta import ANNOTATIONS, LOCAL, LOOKUP, Theta
from epispectra.m1.finemap import COVERAGE_LOW, locus_slices, mass_outside, with_local
from epispectra.panel.traits import HOLDOUT_CHROMS

MIN_EB_LOCI = 30
_MAX_BOUND_OVER = 0.10  # share of loci whose excluded_mass_bound is above COVERAGE_LOW
HOLDOUT_ALPHA = 0.05  # level of the one-sided test on the held-out loci
_TOLERANCE = 1e-9  # of a mean difference without a standard error, for rounding
_N_BOOT = 200
_QUANTILES = (0.025, 0.975)
EB_LOOKUP_NOTICE = (
    "Parameters were estimated from AlphaGenome output. Checking the AlphaGenome terms of use "
    "is the user's responsibility."
)
_HELD_OUT = " and ".join(HOLDOUT_CHROMS)
_REASONS = {
    "too_few_loci": f"fewer than {MIN_EB_LOCI} loci outside {_HELD_OUT}",
    "holdout_worse_than_uniform": "the estimate is worse than a uniform prior on the loci of "
    f"{_HELD_OUT} (one-sided paired t-test, p < {HOLDOUT_ALPHA}), and than the frozen weights",
    "coverage_bound": f"excluded_mass_bound is above {COVERAGE_LOW} in more than "
    f"{_MAX_BOUND_OVER:.0%} of the loci",
}
# What the fits and the held-out scores are computed on, for m5_theta.json.
_WINDOW_BASIS = "all window variants, local annotations only"
_CANDIDATE_BASIS = "candidates only, all annotations"
_HOLDOUT_USE = (
    "the held-out loci are used to choose between the estimate and the frozen weights, "
    "so that the score of the chosen weights is not an independent validation"
)

_Floats = NDArray[np.float64]
_Used = Literal["eb", "fixed"]


@dataclass(frozen=True)
class HoldoutTest:
    """One-sided paired t-test that an estimate is worse than weights of 0.

    It is over the held-out loci, on the log marginal likelihood of each. ``t`` and ``p``
    are None when every locus has the same difference.
    """

    n_loci: int
    mean_diff: float  # estimate minus weights of 0
    se: float
    t: float | None
    df: int
    p: float | None  # lower tail

    @property
    def significant(self) -> bool:
        if self.p is None:
            return self.mean_diff < -_TOLERANCE
        return self.p < HOLDOUT_ALPHA


@dataclass(frozen=True)
class LookupOutcome:
    """The second step: the lookup weights, estimated on the candidates; approximate."""

    used: _Used
    # Why the frozen lookup weights are used: holdout_worse_than_none, or coverage_bound
    # when the whole estimate is rejected for it. None if they are not.
    reason: str | None
    fit: FitResult  # all annotations, with the local weights held at the first step
    # Mean log marginal likelihood per held-out locus on the candidates, with the estimated
    # local weights and the lookup weights none (0), fixed (frozen) and eb.
    holdout: dict[str, float] | None
    holdout_test: HoldoutTest | None  # eb against none; None with fewer than two such loci


@dataclass(frozen=True)
class EbOutcome:
    """What ``estimate_eb`` found and which weights to use."""

    theta: Theta  # for the final posterior
    used: _Used  # for the local weights; those of the lookups have ``lookup.used``
    # Why the frozen weights are used: too_few_loci, holdout_worse_than_uniform or
    # coverage_bound; None if they are not.
    reason: str | None
    fit: FitResult | None  # the estimate of the local weights, also one that is not used
    # Mean log marginal likelihood per held-out locus, on the window with the local
    # annotations: uniform, fixed, eb. None without an estimate or a held-out locus.
    holdout: dict[str, float] | None
    # eb against uniform. None without an estimate or with fewer than two held-out loci.
    holdout_test: HoldoutTest | None
    n_loci_est: int
    # Share of all loci whose bound under the estimate is above COVERAGE_LOW.
    frac_bound_over: float | None
    lookup: LookupOutcome | None = None  # None if the lookup weights were not estimated


def window_batch(m1_variants: pl.DataFrame, local: pl.DataFrame) -> LocusBatch:
    """Every variant with its local annotations, in the order of ``m1_variants``."""
    ends = [rows.stop for rows in locus_slices(m1_variants).values()]
    return LocusBatch(
        log_bf=m1_variants["log_bf"].to_numpy(),
        a=with_local(m1_variants.select("variant_id"), local).select(LOCAL).to_numpy(),
        offsets=np.array([0, *ends], dtype=np.int64),
        names=LOCAL,
    )


def candidate_batch(
    window: LocusBatch, is_candidate: NDArray[np.bool_], annot: pl.DataFrame
) -> LocusBatch:
    """The candidates among the rows of ``window`` with all ``ANNOTATIONS``.

    ``annot`` is the output of ``assemble_annotations``, in the order of the candidates.
    """
    return LocusBatch(
        log_bf=window.log_bf[is_candidate],
        a=annot.select(ANNOTATIONS).to_numpy(),
        offsets=start_offsets(is_candidate)[window.offsets],
        names=ANNOTATIONS,
    )


def local_posterior(window: LocusBatch, theta: Theta) -> _Floats:
    """The posterior of every variant under the ``LOCAL`` weights, as pass 1 computes it."""
    weights = theta.vector(LOCAL)
    alpha = np.zeros(window.log_bf.size)
    for start, stop in pairwise(window.offsets.tolist()):
        score = prior_score(window.a[start:stop], weights)
        alpha[start:stop] = np.exp(log_posterior(window.log_bf[start:stop], score)[0])
    return alpha


def _take_loci(batch: LocusBatch, keep: NDArray[np.bool_]) -> LocusBatch:
    """The loci of ``batch`` for which ``keep`` is true."""
    sizes = np.diff(batch.offsets)
    rows = np.repeat(keep, sizes)
    return LocusBatch(
        log_bf=batch.log_bf[rows],
        a=batch.a[rows],
        offsets=start_offsets(sizes[keep]),
        names=batch.names,
    )


def _bounds(window_local: LocusBatch, is_candidate: NDArray[np.bool_], theta: Theta) -> list[float]:
    """``excluded_mass_bound`` of each locus under ``theta``."""
    alpha, r = local_posterior(window_local, theta), theta.lookup_sum()
    return [
        excluded_mass_bound(mass_outside(alpha[start:stop], is_candidate[start:stop]), r)
        for start, stop in pairwise(window_local.offsets.tolist())
    ]


def _check_inputs(
    cand: LocusBatch,
    window_local: LocusBatch,
    locus_chroms: Sequence[str],
    pass1_candidate: NDArray[np.bool_],
) -> None:
    if cand.names != ANNOTATIONS or window_local.names != LOCAL:
        raise ValueError(f"cand must have the annotations {ANNOTATIONS} and window_local {LOCAL}")
    if len(locus_chroms) != window_local.n_loci:
        raise ValueError(f"{len(locus_chroms)} chromosomes for {window_local.n_loci} loci")
    if pass1_candidate.shape != window_local.log_bf.shape:
        raise ValueError("pass1_candidate must have one value per variant of window_local")
    if not np.array_equal(start_offsets(pass1_candidate)[window_local.offsets], cand.offsets):
        raise ValueError("cand does not hold the candidates of window_local, locus by locus")


def _fit(
    batch: LocusBatch,
    free: Sequence[str],
    fixed: Mapping[str, float],
    theta_frozen: Theta,
    ridge_lambda: float,
    weights: _Floats | None = None,
) -> FitResult:
    """``fit_theta`` from 0 and from the frozen values of the free weights."""
    starts = (dict.fromkeys(free, 0.0), {name: theta_frozen.values[name] for name in free})
    return fit_theta(batch, free, fixed, starts, ridge_lambda, weights)


def _compare(
    batch: LocusBatch, baseline: str, compared: Mapping[str, Mapping[str, float]]
) -> tuple[dict[str, float] | None, HoldoutTest | None]:
    """The mean score per held-out locus of each set of weights, and "eb" against ``baseline``.

    The score of a locus is its log marginal likelihood without the penalty.
    """
    n = batch.n_loci
    if n == 0:
        return None, None
    scores = {
        name: log_marginals(np.array([values[a] for a in batch.names]), batch)
        for name, values in compared.items()
    }
    means = {name: float(values.mean()) for name, values in scores.items()}
    return means, _paired_test(scores["eb"] - scores[baseline])


def _paired_test(d: _Floats) -> HoldoutTest | None:
    """The test that the mean of ``d`` is below 0; None for fewer than two values."""
    n = d.size
    if n < 2:
        return None
    if np.ptp(d) == 0:  # the computed deviation of equal values can be off by rounding
        return HoldoutTest(n, float(d[0]), 0.0, None, n - 1, None)
    mean, se = float(d.mean()), float(d.std(ddof=1)) / math.sqrt(n)
    t = mean / se
    return HoldoutTest(n, mean, se, t, n - 1, float(stdtr(n - 1, t)))


def _replaced(holdout: dict[str, float] | None, test: HoldoutTest | None) -> bool:
    """Whether the frozen weights take the place of an estimate after the held-out check."""
    if holdout is None or test is None:
        return False
    return test.significant and holdout["fixed"] > holdout["eb"]


def _estimate_lookup(
    cand: LocusBatch,
    held_out: NDArray[np.bool_],
    local: Mapping[str, float],
    theta_frozen: Theta,
    ridge_lambda: float,
) -> LookupOutcome:
    """The second step, with the local weights held at ``local``, and its held-out check."""
    fit = _fit(_take_loci(cand, ~held_out), LOOKUP, local, theta_frozen, ridge_lambda)
    compared = {
        "none": {**local, **dict.fromkeys(LOOKUP, 0.0)},
        "fixed": {**theta_frozen.values, **local},
        "eb": fit.theta,
    }
    holdout, test = _compare(_take_loci(cand, held_out), "none", compared)
    if _replaced(holdout, test):
        return LookupOutcome("fixed", "holdout_worse_than_none", fit, holdout, test)
    return LookupOutcome("eb", None, fit, holdout, test)


def _intervals(
    window: LocusBatch,
    cand: LocusBatch | None,
    theta_frozen: Theta,
    ridge_lambda: float,
    seed: int,
) -> dict[str, tuple[float, float]]:
    """Bootstrap intervals of the local weights and, with ``cand``, of the lookup weights.

    Every replicate draws loci once and repeats the whole estimate on them, so that the
    intervals of the lookup weights include the spread of the local ones.
    """
    names = LOCAL if cand is None else ANNOTATIONS
    rng = np.random.default_rng(seed)
    refits = np.empty((_N_BOOT, len(names)), dtype=np.float64)
    for b in range(_N_BOOT):
        counts = resample_counts(rng, window.n_loci, None)
        fit = _fit(window, LOCAL, {}, theta_frozen, ridge_lambda, counts)
        if cand is not None:
            fit = _fit(cand, LOOKUP, fit.theta, theta_frozen, ridge_lambda, counts)
        refits[b] = [fit.theta[name] for name in names]
    low, high = np.quantile(refits, _QUANTILES, axis=0)
    return {name: (float(low[i]), float(high[i])) for i, name in enumerate(names)}


def estimate_eb(
    cand: LocusBatch,
    window_local: LocusBatch,
    locus_chroms: Sequence[str],
    pass1_candidate: NDArray[np.bool_],
    theta_frozen: Theta,
    cfg: PriorConfig,
    seed: int,
) -> EbOutcome:
    """Estimate the local weights from the loci of the run, and check the estimate.

    ``cand`` holds the candidates with all ``ANNOTATIONS``, ``window_local`` every variant
    with the ``LOCAL`` ones, both in the same order of loci. ``pass1_candidate`` marks the
    candidates among the rows of ``window_local``. Loci on ``HOLDOUT_CHROMS`` are never
    estimated from.

    The local weights maximize the penalized marginal likelihood of ``window_local``. No
    lookup annotation takes part, so that they are marginal weights: ``ctx_active``
    includes the average effect of its interaction with the lookup score. The lookup
    weights are those of ``theta_frozen``.

    With ``cfg.eb_include_lookup`` and an estimate that passes the held-out check, a second
    step estimates the lookup weights on ``cand`` with the local weights held. These are
    approximate. Their own held-out check is against lookup weights of 0, and the local
    estimate is kept whatever its result is.

    The held-out check replaces an estimate by the frozen weights if it is significantly
    worse than weights of 0 (``HoldoutTest``) and the frozen weights have a higher mean
    score than the estimate. With fewer than two held-out loci there is no test and the
    estimate is kept. The held-out loci thus choose between the estimate and the frozen
    weights, and their scores are not an independent validation of the choice.

    ``theta_frozen`` is given back when there are fewer than ``MIN_EB_LOCI`` loci to
    estimate from, when the held-out check replaces the local estimate, or when ``excluded_mass_bound``, computed anew with the weights of both steps, is
    above ``COVERAGE_LOW`` in more than 10% of all loci. The first that holds is the reason.

    The intervals of the weights that are used as estimated are quantiles over repetitions
    of the estimate on resampled loci.
    """
    _check_inputs(cand, window_local, locus_chroms, pass1_candidate)
    held_out = np.array([chrom in HOLDOUT_CHROMS for chrom in locus_chroms], dtype=np.bool_)
    n_est = int((~held_out).sum())
    if n_est < MIN_EB_LOCI:
        return EbOutcome(theta_frozen, "fixed", "too_few_loci", None, None, None, n_est, None)

    ridge = cfg.ridge_lambda
    window = _take_loci(window_local, ~held_out)
    fit = _fit(window, LOCAL, {}, theta_frozen, ridge)
    compared = {
        "uniform": dict.fromkeys(LOCAL, 0.0),
        "fixed": theta_frozen.values,
        "eb": fit.theta,
    }
    holdout, test = _compare(_take_loci(window_local, held_out), "uniform", compared)
    worse = _replaced(holdout, test)

    values = {**theta_frozen.values, **fit.theta}
    source = {**theta_frozen.source, "local": "eb"}
    lookup = None
    if cfg.eb_include_lookup and not worse:
        lookup = _estimate_lookup(cand, held_out, fit.theta, theta_frozen, ridge)
        if lookup.used == "eb":
            values, source["lookup"] = lookup.fit.theta, "eb"
    estimate = Theta(values=values, source=source, version="eb")
    bounds = _bounds(window_local, pass1_candidate, estimate)
    over = sum(bound > COVERAGE_LOW for bound in bounds) / len(bounds)

    if worse:
        reason = "holdout_worse_than_uniform"
        return EbOutcome(theta_frozen, "fixed", reason, fit, holdout, test, n_est, over)
    if over > _MAX_BOUND_OVER:
        reason = "coverage_bound"
        if lookup is not None and lookup.used == "eb":
            lookup = dataclasses.replace(lookup, used="fixed", reason=reason)
        return EbOutcome(theta_frozen, "fixed", reason, fit, holdout, test, n_est, over, lookup)

    both = lookup is not None and lookup.used == "eb"
    est_cand = _take_loci(cand, ~held_out) if both else None
    intervals = _intervals(window, est_cand, theta_frozen, ridge, seed)
    estimate = dataclasses.replace(estimate, intervals=intervals)
    return EbOutcome(estimate, "eb", None, fit, holdout, test, n_est, over, lookup)


def estimate_from_tables(
    m1_variants: pl.DataFrame,
    m1_loci: pl.DataFrame,
    annot: pl.DataFrame,
    local: pl.DataFrame,
    theta_frozen: Theta,
    cfg: PriorConfig,
    seed: int,
) -> EbOutcome:
    """``estimate_eb`` on the tables of a run; ``annot`` is in the order of the candidates."""
    window = window_batch(m1_variants, local)
    is_candidate = m1_variants["is_candidate"].to_numpy()
    cand = candidate_batch(window, is_candidate, annot)
    chrom_of = dict(m1_loci.select("locus_id", "chrom").iter_rows())
    chroms = [chrom_of[locus_id] for locus_id in locus_slices(m1_variants)]
    return estimate_eb(cand, window, chroms, is_candidate, theta_frozen, cfg, seed)


def _fit_json(fit: FitResult, names: Sequence[str]) -> dict[str, Any]:
    return {
        "theta": {name: fit.theta[name] for name in names},
        "objective": fit.objective,
        "converged": fit.converged,
    }


def _test_json(test: HoldoutTest | None) -> dict[str, Any] | None:
    return (
        None
        if test is None
        else {
            **dataclasses.asdict(test),
            "alpha": HOLDOUT_ALPHA,
            "significant": test.significant,
        }
    )


def outcome_json(outcome: EbOutcome, n_loci: int, cfg: PriorConfig, seed: int) -> dict[str, Any]:
    """What ``m5_theta.json`` records in mode "eb" beside the entries of every mode."""
    fit, lookup = outcome.fit, outcome.lookup
    return {
        "used": outcome.used,
        "reason": outcome.reason,
        # The estimate itself, also when the frozen weights are used.
        "fit": None if fit is None else _fit_json(fit, LOCAL),
        "fit_basis": _WINDOW_BASIS,
        "multiple_optima": None if fit is None else fit.multiple_optima,
        "holdout": outcome.holdout,
        "holdout_test": _test_json(outcome.holdout_test),
        "holdout_basis": _WINDOW_BASIS,
        "holdout_use": _HOLDOUT_USE,
        "n_loci_est": outcome.n_loci_est,
        "n_loci_holdout": n_loci - outcome.n_loci_est,
        "frac_bound_over": outcome.frac_bound_over,
        "lookup": None
        if lookup is None
        else {
            "used": lookup.used,
            "reason": lookup.reason,
            "fit": _fit_json(lookup.fit, LOOKUP),
            "fit_basis": _CANDIDATE_BASIS,
            "multiple_optima": lookup.fit.multiple_optima,
            "holdout": lookup.holdout,
            "holdout_test": _test_json(lookup.holdout_test),
            "holdout_basis": _CANDIDATE_BASIS,
            "holdout_use": _HOLDOUT_USE,
            "approximate": True,
        },
        "eb_include_lookup": cfg.eb_include_lookup,
        "ridge_lambda": cfg.ridge_lambda,
        "n_boot": _N_BOOT if outcome.used == "eb" else 0,
        "seed": seed,
    }


def _kept_warning(what: str, baseline: str, test: HoldoutTest) -> str:
    p = "the same difference at every locus" if test.p is None else f"p = {test.p:.2g}"
    return (
        f'prior.mode "eb": the {what} is kept although it scored below {baseline} on the loci '
        f"of {_HELD_OUT} ({p}), because it is not below the frozen weights there"
    )


def outcome_warnings(outcome: EbOutcome) -> list[str]:
    """What a user of mode "eb" must know; for the log and the stage record."""
    warnings: list[str] = []
    fit, lookup = outcome.fit, outcome.lookup
    if outcome.reason is not None:
        warnings.append(
            f'prior.mode "eb": the frozen weights are used ({outcome.reason}): '
            f"{_REASONS[outcome.reason]}"
        )
    if fit is None:
        return warnings
    if outcome.holdout_test is None:
        warnings.append(
            'prior.mode "eb": the estimate was not tested on held-out loci: fewer than two '
            f"held-out loci ({' or '.join(HOLDOUT_CHROMS)}) were available"
        )
    elif outcome.used == "eb" and outcome.holdout_test.significant:
        warnings.append(_kept_warning("estimate", "the uniform prior", outcome.holdout_test))
    if not fit.converged or (lookup is not None and not lookup.fit.converged):
        warnings.append('prior.mode "eb": the optimizer did not report convergence')
    if lookup is not None:
        if lookup.reason == "holdout_worse_than_none":
            warnings.append(
                'prior.mode "eb": the frozen lookup weights are used (holdout_worse_than_none): '
                f"the estimated ones are worse than weights of 0 on the loci of {_HELD_OUT} "
                f"(one-sided paired t-test, p < {HOLDOUT_ALPHA}), and than the frozen ones"
            )
        elif (test := lookup.holdout_test) and lookup.used == "eb" and test.significant:
            warnings.append(
                _kept_warning("estimate of the lookup weights", "lookup weights of 0", test)
            )
        warnings.append(EB_LOOKUP_NOTICE)
    return warnings
