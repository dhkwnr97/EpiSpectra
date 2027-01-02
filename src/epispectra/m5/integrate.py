"""The final posterior over the candidates with its evidence ledger: stage ``m5``.

The posterior is computed on the candidates of pass 1. The uniform-prior baseline
(``alpha_uniform`` and the columns named after it) always refers to the whole window.

In mode "eb" the local weights are first estimated from the loci of the run itself, by
``estimate_eb``, which gives the frozen weights back when a check of the estimate fails.
"""

import dataclasses
import math
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from itertools import pairwise
from pathlib import Path
from typing import Any, Literal

import numpy as np
import polars as pl
from numpy.typing import NDArray
from scipy.stats import norm

from epispectra.bundle.manifest import identity_files
from epispectra.bundle.reader import Bundle
from epispectra.config import PriorConfig, config_hash
from epispectra.core.candidates import excluded_mass_bound
from epispectra.core.diagnostics import (
    THETA_FACTORS,
    W_FACTORS,
    close_competitor,
    prior_dominated,
    top_stable_under_theta,
    top_stable_under_w,
)
from epispectra.core.eb import (
    FitResult,
    LocusBatch,
    bootstrap_theta,
    fit_theta,
    mean_log_marginal,
)
from epispectra.core.posterior import (
    Ledger,
    credible_set,
    log_posterior,
    make_ledger,
    prior_score,
)
from epispectra.core.theta import ANNOTATIONS, BOUNDS, LOCAL, LOOKUP, Theta, uniform_theta
from epispectra.m1.finemap import (
    COVERAGE_LOW,
    locus_slices,
    mass_outside,
    read_local,
    resolve_w,
    with_local,
)
from epispectra.panel.traits import HOLDOUT_CHROMS
from epispectra.pipeline import RunContext
from epispectra.provenance import StageRecord, make_stage_record, sha256_file
from epispectra.schemas import (
    M0_VARIANTS,
    M1_LOCI,
    M1_VARIANTS,
    M2_VARIANT,
    M5_LOCI,
    M5_POSTERIOR,
    validate_columns,
)

STAGE = "m5"
# ``runtime`` is read but not hashed: the threads do not change any output, and a run with
# another seed has another run directory.
SECTIONS = ("input", "finemap", "prior", "sequence")
POSTERIOR_OUTPUT = "m5_posterior.parquet"
LOCI_OUTPUT = "m5_loci.parquet"
THETA_OUTPUT = "m5_theta.json"

_TOLERANCE = 1e-9
_MAX_NAMED = 10

# The rules of mode "eb".
MIN_EB_LOCI = 30
_MAX_BOUND_OVER = 0.10  # share of loci whose excluded_mass_bound is above COVERAGE_LOW
_N_BOOT = 200
_QUANTILES = (0.025, 0.975)
EB_LOOKUP_NOTICE = (
    "Parameters were estimated from AlphaGenome output. Checking the AlphaGenome terms of use "
    "is the user's responsibility."
)
_REASONS = {
    "too_few_loci": f"fewer than {MIN_EB_LOCI} loci outside {' and '.join(HOLDOUT_CHROMS)}",
    "holdout_worse_than_uniform": "the estimate is worse than a uniform prior on the loci of "
    + " and ".join(HOLDOUT_CHROMS),
    "coverage_bound": f"excluded_mass_bound is above {COVERAGE_LOW} in more than "
    f"{_MAX_BOUND_OVER:.0%} of the loci",
}

Mode = Literal["uniform", "fixed", "eb"]
_Floats = NDArray[np.float64]


def assemble_annotations(
    candidates: pl.DataFrame, local: pl.DataFrame, m2_variant: pl.DataFrame | None
) -> pl.DataFrame:
    """``variant_id``, ``ANNOTATIONS`` and ``backend_missing``, in the order of ``candidates``.

    A candidate has no lookup value when there is no lookup table, or when the table has
    no row or no score for it or calls it missing. Its ``backend_missing`` is then true,
    and each lookup annotation is the median of that annotation over the candidates of
    its locus that have a score, or 0 where none has. With a lookup table,
    ``candidates`` needs ``locus_id``.
    """
    if m2_variant is None:
        table = with_local(candidates.select("variant_id"), local)
        table = table.with_columns(score=pl.lit(None, dtype=pl.Float64))
        locus = None
    else:
        table = with_local(candidates.select("locus_id", "variant_id"), local)
        found = m2_variant.filter(~pl.col("backend_missing"))
        table = table.join(
            found.select(
                "variant_id", pl.col("ag_impact").cast(pl.Float64).fill_nan(None).alias("score")
            ),
            on="variant_id",
            how="left",
            validate="m:1",
            maintain_order="left",
        )
        locus = "locus_id"

    def filled(value: pl.Expr) -> pl.Expr:
        if locus is not None:
            value = value.fill_null(value.median().over(locus))
        return value.fill_null(0.0)

    return table.select(
        "variant_id",
        *LOCAL,
        filled(pl.col("score")).alias("ag_impact"),
        filled(pl.col("score") * pl.col("ctx_active")).alias("ag_x_ctx"),
        backend_missing=pl.col("score").is_null(),
    )


@dataclass(frozen=True)
class EbOutcome:
    """What ``estimate_eb`` found and which weights to use."""

    theta: Theta  # for the final posterior
    used: Literal["eb", "fixed"]
    # Why the frozen weights are used: too_few_loci, holdout_worse_than_uniform or
    # coverage_bound; None if they are not.
    reason: str | None
    fit: FitResult | None  # the estimate, also one that is not used
    # Mean log marginal likelihood per held-out locus: uniform, fixed, eb. None without an
    # estimate or a held-out locus.
    holdout: dict[str, float] | None
    n_loci_est: int
    # Share of all loci whose bound under the estimate is above COVERAGE_LOW.
    frac_bound_over: float | None


def _take_loci(batch: LocusBatch, keep: NDArray[np.bool_]) -> LocusBatch:
    """The loci of ``batch`` for which ``keep`` is true."""
    sizes = np.diff(batch.offsets)
    rows = np.repeat(keep, sizes)
    return LocusBatch(
        log_bf=batch.log_bf[rows],
        a=batch.a[rows],
        offsets=np.concatenate([[0], np.cumsum(sizes[keep], dtype=np.int64)]),
        names=batch.names,
    )


def _local_posterior(batch: LocusBatch, theta: Theta) -> _Floats:
    """The posterior of every variant under the ``LOCAL`` weights, as pass 1 computes it."""
    weights = theta.vector(LOCAL)
    alpha = np.zeros(batch.log_bf.size)
    for start, stop in pairwise(batch.offsets.tolist()):
        score = prior_score(batch.a[start:stop], weights)
        alpha[start:stop] = np.exp(log_posterior(batch.log_bf[start:stop], score)[0])
    return alpha


def _bounds(window_local: LocusBatch, is_candidate: NDArray[np.bool_], theta: Theta) -> list[float]:
    """``excluded_mass_bound`` of each locus under ``theta``."""
    alpha, r = _local_posterior(window_local, theta), theta.lookup_sum()
    return [
        excluded_mass_bound(mass_outside(alpha[start:stop], is_candidate[start:stop]), r)
        for start, stop in pairwise(window_local.offsets.tolist())
    ]


def _check_eb_inputs(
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
    before = np.concatenate([[0], np.cumsum(pass1_candidate, dtype=np.int64)])
    if not np.array_equal(before[window_local.offsets], cand.offsets):
        raise ValueError("cand does not hold the candidates of window_local, locus by locus")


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
    candidates among the rows of ``window_local``.

    The penalized marginal likelihood of ``cand`` is maximized over the local weights with
    the lookup weights of ``theta_frozen`` held fixed, or over all weights with
    ``cfg.eb_include_lookup``. Loci on ``HOLDOUT_CHROMS`` are never estimated from. The
    intervals are quantiles over refits on resampled loci.

    ``theta_frozen`` is given back when there are fewer than ``MIN_EB_LOCI`` loci to
    estimate from, when the estimate is worse than the uniform prior on the held-out loci,
    or when ``excluded_mass_bound``, computed anew with the estimate, is above
    ``COVERAGE_LOW`` in more than 10% of all loci. The first that holds is the reason.
    """
    _check_eb_inputs(cand, window_local, locus_chroms, pass1_candidate)
    held_out = np.array([chrom in HOLDOUT_CHROMS for chrom in locus_chroms], dtype=np.bool_)
    n_est = int((~held_out).sum())
    if n_est < MIN_EB_LOCI:
        return EbOutcome(theta_frozen, "fixed", "too_few_loci", None, None, n_est, None)

    free = ANNOTATIONS if cfg.eb_include_lookup else LOCAL
    fixed = {name: theta_frozen.values[name] for name in ANNOTATIONS if name not in free}
    starts = (dict.fromkeys(free, 0.0), {name: theta_frozen.values[name] for name in free})
    batch = _take_loci(cand, ~held_out)
    fit = fit_theta(batch, free, fixed, starts, cfg.ridge_lambda)
    source = {
        "local": "eb",
        "lookup": "eb" if free == ANNOTATIONS else theta_frozen.source["lookup"],
    }
    estimate = Theta(values=fit.theta, source=source, version="eb")

    holdout = None
    if held_out.any():
        unseen = _take_loci(cand, held_out)
        compared = {"uniform": uniform_theta(), "fixed": theta_frozen, "eb": estimate}
        holdout = {
            name: mean_log_marginal(theta.vector(), unseen) for name, theta in compared.items()
        }
    bounds = _bounds(window_local, pass1_candidate, estimate)
    over = sum(bound > COVERAGE_LOW for bound in bounds) / len(bounds)

    reason = None
    # More than rounding: loci with one candidate have the same value under any weights.
    if holdout is not None and holdout["uniform"] - holdout["eb"] > _TOLERANCE:
        reason = "holdout_worse_than_uniform"
    elif over > _MAX_BOUND_OVER:
        reason = "coverage_bound"
    if reason is not None:
        return EbOutcome(theta_frozen, "fixed", reason, fit, holdout, n_est, over)

    boot = bootstrap_theta(batch, free, fixed, starts, cfg.ridge_lambda, n_boot=_N_BOOT, seed=seed)
    low, high = np.quantile(boot, _QUANTILES, axis=0)
    intervals = {name: (float(low[i]), float(high[i])) for i, name in enumerate(free)}
    estimate = dataclasses.replace(estimate, intervals=intervals)
    return EbOutcome(estimate, "eb", None, fit, holdout, n_est, over)


@dataclass(frozen=True)
class IntegrateOutputs:
    posterior: pl.DataFrame  # M5_POSTERIOR, one row per candidate
    loci: pl.DataFrame  # M5_LOCI
    theta_json: dict[str, Any]


@dataclass(frozen=True)
class _Window:
    """All variants of one locus, in window order."""

    first: int  # the row of the first variant in the window table
    alpha_uniform: _Floats
    alpha_local: _Floats  # under the local weights of the final posterior
    is_candidate: NDArray[np.bool_]
    id_rank: NDArray[np.int64]  # order of the variant IDs


@dataclass(frozen=True)
class _Candidates:
    """The candidates of one locus, in window order."""

    log_bf: _Floats
    a: _Floats  # (n, annotations)
    z: _Floats
    v: _Floats


@dataclass(frozen=True)
class _LocusResult:
    """The results of one locus. The arrays are in rank order."""

    rows: NDArray[np.int64]  # rows of the window table
    places: NDArray[np.int64]  # places among the candidates of the locus
    ledger: Ledger
    alpha: _Floats
    in_cs: NDArray[np.bool_]
    in_cs_uniform: NDArray[np.bool_]
    close_competitor: NDArray[np.bool_]
    prior_dominated: NDArray[np.bool_]
    residual: float  # the largest error of the ledger and of the sum of alpha
    cs_size_uniform: int
    top_uniform: int  # row of the window table
    bound: float
    uniform_outside: float
    w_stable: bool
    theta_stable: bool


def _by_rank(alpha: _Floats, id_rank: NDArray[np.int64]) -> NDArray[np.int64]:
    """The order of falling ``alpha``; ties by variant ID."""
    return np.lexsort((id_rank, -alpha))


def _integrate_locus(
    window: _Window, candidates: _Candidates, theta: Theta, w: float, level: float
) -> _LocusResult:
    ledger = make_ledger(candidates.log_bf, candidates.a, theta.vector())
    alpha = np.exp(ledger.log_alpha)
    chosen = np.flatnonzero(window.is_candidate)
    order = _by_rank(alpha, window.id_rank[chosen])
    ranked = alpha[order]

    uniform_order = _by_rank(window.alpha_uniform, window.id_rank)
    in_cs_uniform = np.zeros(window.alpha_uniform.shape, dtype=np.bool_)
    in_cs_uniform[uniform_order] = credible_set(window.alpha_uniform[uniform_order], level)

    # In rank order, so that the top variant of equal ones is the same everywhere.
    log_bf, a = candidates.log_bf[order], candidates.a[order]
    score = ledger.contrib[order].sum(axis=1)
    m_out = mass_outside(window.alpha_local, window.is_candidate)
    return _LocusResult(
        rows=window.first + chosen[order],
        places=order,
        ledger=ledger,
        alpha=ranked,
        in_cs=credible_set(ranked, level),
        in_cs_uniform=in_cs_uniform[chosen[order]],
        close_competitor=close_competitor(ranked),
        prior_dominated=prior_dominated(ranked, window.alpha_uniform[chosen[order]]),
        # np.maximum keeps a NaN, which the check then refuses.
        residual=float(np.maximum(ledger.residual().max(), abs(alpha.sum() - 1.0))),
        cs_size_uniform=int(in_cs_uniform.sum()),
        top_uniform=window.first + int(uniform_order[0]),
        bound=excluded_mass_bound(m_out, theta.lookup_sum()),
        uniform_outside=mass_outside(window.alpha_uniform, window.is_candidate),
        w_stable=top_stable_under_w(candidates.z[order], candidates.v[order], score, w),
        theta_stable=top_stable_under_theta(log_bf, a, theta),
    )


def _check(locus_ids: Sequence[str], results: Sequence[_LocusResult]) -> None:
    """Fail if the ledger or the sum of ``alpha`` of a locus is off by more than 1e-9."""
    failed = [
        (locus_id, result.residual)
        for locus_id, result in zip(locus_ids, results, strict=True)
        if not result.residual <= _TOLERANCE
    ]
    if failed:
        names = ", ".join(locus_id for locus_id, _ in failed[:_MAX_NAMED])
        more = ", ..." if len(failed) > _MAX_NAMED else ""
        largest = float(np.max([residual for _, residual in failed]))
        raise RuntimeError(
            f"the posterior of {len(failed)} loci does not add up ({names}{more}): "
            f"largest residual {largest:.3e}, allowed {_TOLERANCE:.0e}"
        )


def _candidate_table(
    m1_variants: pl.DataFrame, m0: pl.DataFrame, annot: pl.DataFrame
) -> pl.DataFrame:
    """The candidates in window order with their annotations and their M0 columns."""
    validate_columns(annot, ("variant_id", *ANNOTATIONS, "backend_missing"), "annot")
    statistics = m0.select(
        "variant_id",
        "z",
        "v",
        pl.col("flags")
        .cast(pl.List(pl.String))
        .list.contains("direction_ambiguous")
        .alias("direction_ambiguous"),
    )
    table = m1_variants.filter("is_candidate")
    for name, other, column in (
        ("annotations", annot.select("variant_id", *ANNOTATIONS, "backend_missing"), "ag_impact"),
        ("M0 variants", statistics, "z"),
    ):
        table = table.join(
            other, on="variant_id", how="left", validate="m:1", maintain_order="left"
        )
        missing = table[column].null_count()
        if missing:
            raise ValueError(f"the {name} lack {missing} candidates")
    return table


def _stack(arrays: Sequence[NDArray[Any]], empty: NDArray[Any]) -> NDArray[Any]:
    return np.concatenate([empty, *arrays])


def _posterior_table(
    m1_variants: pl.DataFrame,
    candidates: pl.DataFrame,
    starts: Sequence[int],
    results: Sequence[_LocusResult],
) -> pl.DataFrame:
    """The ``M5_POSTERIOR`` table. ``starts`` is each locus's first row in ``candidates``."""
    integers, floats = np.zeros(0, dtype=np.int64), np.zeros(0)
    bools = np.zeros(0, dtype=np.bool_)
    rows = _stack([r.rows for r in results], integers)
    own = _stack([s + r.places for s, r in zip(starts, results, strict=True)], integers)
    contrib = _stack([r.ledger.contrib[r.places] for r in results], np.zeros((0, len(ANNOTATIONS))))
    alpha = _stack([r.alpha for r in results], floats)
    table = pl.concat(
        [
            m1_variants[rows].select("locus_id", "variant_id", "log_bf", "alpha_uniform"),
            candidates[own].select(*ANNOTATIONS, "backend_missing", "direction_ambiguous"),
        ],
        how="horizontal",
    ).with_columns(
        *(pl.Series(f"contrib_{name}", contrib[:, i]) for i, name in enumerate(ANNOTATIONS)),
        pl.Series("prior_score", contrib.sum(axis=1)),
        pl.Series(
            "log_z_locus",
            _stack([np.full(r.rows.size, r.ledger.log_z) for r in results], floats),
        ),
        pl.Series("log_alpha", _stack([r.ledger.log_alpha[r.places] for r in results], floats)),
        pl.Series("alpha", alpha),
        pl.Series("pip", alpha),  # one signal per locus
        pl.Series("in_cs95", _stack([r.in_cs for r in results], bools)),
        pl.Series("in_cs95_uniform", _stack([r.in_cs_uniform for r in results], bools)),
        pl.Series("rank", _stack([np.arange(1, r.rows.size + 1) for r in results], integers)).cast(
            pl.UInt32
        ),
        pl.Series("close_competitor", _stack([r.close_competitor for r in results], bools)),
        pl.Series("prior_dominated", _stack([r.prior_dominated for r in results], bools)),
    )
    # In alphabetical order, so that the lists are sorted.
    names = ("backend_missing", "close_competitor", "direction_ambiguous", "prior_dominated")
    flags = pl.concat_list(
        pl.when(pl.col(name)).then(pl.lit(name, dtype=pl.String)) for name in names
    )
    return table.with_columns(flags=flags.list.drop_nulls()).select(M5_POSTERIOR)


def _locus_flags(result: _LocusResult, lowered: bool) -> list[str]:
    present = {
        "coverage_low": result.bound > COVERAGE_LOW,
        "coverage_lowered": lowered,
        "single_signal_assumed": True,
        "theta_sensitive": not result.theta_stable,
        "w_sensitive": not result.w_stable,
    }
    return sorted(name for name, holds in present.items() if holds)


def _loci_table(
    m1_variants: pl.DataFrame, m1_loci: pl.DataFrame, results: Sequence[_LocusResult]
) -> pl.DataFrame:
    """The ``M5_LOCI`` table, in the order of ``m1_loci``."""
    ids = m1_variants["variant_id"]
    top = ids.gather([int(r.rows[0]) for r in results])
    top_uniform = ids.gather([r.top_uniform for r in results])
    # The log of the survival function, so that a tiny p does not underflow.
    log_p = np.asarray(norm.logsf(np.abs(m1_loci["lead_z"].to_numpy()))) + math.log(2)
    lowered = ["coverage_lowered" in flags for flags in m1_loci["flags"].to_list()]
    return m1_loci.with_columns(
        pl.Series("excluded_mass_bound", [r.bound for r in results], dtype=pl.Float64),
        pl.Series("uniform_mass_outside", [r.uniform_outside for r in results], dtype=pl.Float64),
        pl.Series("lead_neg_log10_p", -log_p / math.log(10), dtype=pl.Float64),
        pl.Series("cs95_size", [int(r.in_cs.sum()) for r in results], dtype=pl.UInt32),
        pl.Series("cs95_size_uniform", [r.cs_size_uniform for r in results], dtype=pl.UInt32),
        top.alias("top_variant"),
        top_uniform.alias("top_variant_uniform"),
        (top != top_uniform).alias("prior_changed_top"),
        pl.Series("w_stable", [r.w_stable for r in results], dtype=pl.Boolean),
        pl.Series("theta_stable", [r.theta_stable for r in results], dtype=pl.Boolean),
        pl.Series(
            "flags",
            [_locus_flags(r, low) for r, low in zip(results, lowered, strict=True)],
            dtype=pl.List(pl.String),
        ),
    ).select(M5_LOCI)


def integrate(
    m1_variants: pl.DataFrame,
    m1_loci: pl.DataFrame,
    m0: pl.DataFrame,
    annot: pl.DataFrame,
    theta: Theta,
    mode: Mode,
    w: float,
    level: float = 0.95,
    threads: int = 1,
    *,
    local: pl.DataFrame | None = None,
) -> IntegrateOutputs:
    """The posterior of the candidates, the locus summary and the weights behind them.

    ``annot`` is the output of ``assemble_annotations`` for the candidates. Mode "uniform"
    sets every weight to 0, whatever ``theta`` is. Mode "fixed" uses ``theta``, whose local
    weights must be those of pass 1; without a lookup backend the caller sets its lookup
    weights to 0. Mode "eb" uses ``theta`` too, the weights of ``estimate_eb``, and needs
    ``local``, the local annotations of every variant of ``m1_variants``, because its local
    weights can differ from those of pass 1.

    ``excluded_mass_bound`` takes the mass outside the candidates of the window-wide
    posterior under the local weights used here, and the sum of the lookup weights used
    here. In mode "uniform" it is therefore ``uniform_mass_outside``.

    Raises ``RuntimeError`` naming the loci whose ledger or ``alpha`` sum is off by more
    than 1e-9. The number of threads does not change the result.
    """
    if mode == "eb" and local is None:
        raise ValueError('mode "eb" needs the local annotations of the window')
    if mode == "uniform":
        theta = uniform_theta()
    slices = locus_slices(m1_variants)
    locus_ids: list[str] = m1_loci["locus_id"].to_list()
    if set(slices) != set(locus_ids):
        raise ValueError("m1_variants and m1_loci do not hold the same loci")
    candidates = _candidate_table(m1_variants, m0, annot)

    is_candidate = m1_variants["is_candidate"].to_numpy()
    before = np.concatenate([[0], np.cumsum(is_candidate, dtype=np.int64)])
    alpha_uniform = m1_variants["alpha_uniform"].to_numpy()
    if mode == "uniform":
        alpha_local = alpha_uniform
    elif mode == "eb" and local is not None:
        alpha_local = _local_posterior(_window_batch(m1_variants, local), theta)
    else:
        alpha_local = m1_variants["alpha_pass1"].to_numpy()
    id_rank = m1_variants["variant_id"].rank("ordinal").cast(pl.Int64).to_numpy()
    a = candidates.select(ANNOTATIONS).to_numpy()
    log_bf, z, v = (candidates[name].to_numpy() for name in ("log_bf", "z", "v"))

    def one(locus_id: str) -> _LocusResult:
        rows = slices[locus_id]
        own = slice(int(before[rows.start]), int(before[rows.stop]))
        window = _Window(
            first=rows.start,
            alpha_uniform=alpha_uniform[rows],
            alpha_local=alpha_local[rows],
            is_candidate=is_candidate[rows],
            id_rank=id_rank[rows],
        )
        return _integrate_locus(
            window, _Candidates(log_bf[own], a[own], z[own], v[own]), theta, w, level
        )

    with ThreadPoolExecutor(max_workers=threads) as pool:
        results = list(pool.map(one, locus_ids))  # in locus order
    _check(locus_ids, results)
    starts = [int(before[slices[locus_id].start]) for locus_id in locus_ids]
    return IntegrateOutputs(
        posterior=_posterior_table(m1_variants, candidates, starts, results),
        loci=_loci_table(m1_variants, m1_loci, results),
        theta_json={
            "mode": mode,
            "theta": {name: theta.values[name] for name in ANNOTATIONS},
            "source": dict(theta.source),
            "version": theta.version,
            "w": w,
        },
    )


def _window_batch(m1_variants: pl.DataFrame, local: pl.DataFrame) -> LocusBatch:
    """Every variant with its local annotations, in the order of ``m1_variants``."""
    ends = [rows.stop for rows in locus_slices(m1_variants).values()]
    return LocusBatch(
        log_bf=m1_variants["log_bf"].to_numpy(),
        a=with_local(m1_variants.select("variant_id"), local).select(LOCAL).to_numpy(),
        offsets=np.array([0, *ends], dtype=np.int64),
        names=LOCAL,
    )


def _estimate(
    m1_variants: pl.DataFrame,
    m1_loci: pl.DataFrame,
    annot: pl.DataFrame,
    local: pl.DataFrame,
    theta_frozen: Theta,
    cfg: PriorConfig,
    seed: int,
) -> EbOutcome:
    """``estimate_eb`` on the tables of a run; ``annot`` is in the order of the candidates."""
    window = _window_batch(m1_variants, local)
    is_candidate = m1_variants["is_candidate"].to_numpy()
    before = np.concatenate([[0], np.cumsum(is_candidate, dtype=np.int64)])
    cand = LocusBatch(
        log_bf=window.log_bf[is_candidate],
        a=annot.select(ANNOTATIONS).to_numpy(),
        offsets=before[window.offsets],
        names=ANNOTATIONS,
    )
    chrom_of = dict(m1_loci.select("locus_id", "chrom").iter_rows())
    chroms = [chrom_of[locus_id] for locus_id in locus_slices(m1_variants)]
    return estimate_eb(cand, window, chroms, is_candidate, theta_frozen, cfg, seed)


def _eb_json(outcome: EbOutcome, loci: pl.DataFrame, cfg: PriorConfig, seed: int) -> dict[str, Any]:
    """What ``m5_theta.json`` records in mode "eb" beside the entries of every mode.

    ``loci`` is the final ``M5_LOCI`` table, which the sensitivity summary counts.
    """
    fit, intervals = outcome.fit, outcome.theta.intervals
    return {
        "used": outcome.used,
        "reason": outcome.reason,
        "intervals": None if intervals is None else {k: list(v) for k, v in intervals.items()},
        "constraints": {name: list(BOUNDS[name]) for name in ANNOTATIONS},
        # The estimate itself, also when the frozen weights are used.
        "fit": None
        if fit is None
        else {"theta": fit.theta, "objective": fit.objective, "converged": fit.converged},
        "multiple_optima": None if fit is None else fit.multiple_optima,
        "holdout": outcome.holdout,
        "n_loci_est": outcome.n_loci_est,
        "n_loci_holdout": loci.height - outcome.n_loci_est,
        "frac_bound_over": outcome.frac_bound_over,
        "eb_include_lookup": cfg.eb_include_lookup,
        "ridge_lambda": cfg.ridge_lambda,
        "n_boot": _N_BOOT if outcome.used == "eb" else 0,
        "seed": seed,
        # Loci whose top variant changes when the weights, or W, are multiplied by a factor.
        "sensitivity": {
            "n_loci": loci.height,
            "theta": {
                "factors": list(THETA_FACTORS),
                "n_top_changed": int((~loci["theta_stable"]).sum()),
            },
            "w": {"factors": list(W_FACTORS), "n_top_changed": int((~loci["w_stable"]).sum())},
        },
    }


def _eb_warnings(outcome: EbOutcome, cfg: PriorConfig) -> list[str]:
    """What a user of mode "eb" must know; for the log and the stage record."""
    warnings: list[str] = []
    if outcome.reason is not None:
        warnings.append(
            f'prior.mode "eb": the frozen weights are used ({outcome.reason}): '
            f"{_REASONS[outcome.reason]}"
        )
    if outcome.fit is None:
        return warnings
    if outcome.holdout is None:
        warnings.append(
            'prior.mode "eb": the estimate was not compared on held-out loci: no locus on '
            + " or ".join(HOLDOUT_CHROMS)
        )
    if not outcome.fit.converged:
        warnings.append('prior.mode "eb": the optimizer did not report convergence')
    if cfg.eb_include_lookup:
        warnings.append(EB_LOOKUP_NOTICE)
    return warnings


def _without_lookup(theta: Theta) -> Theta:
    """``theta`` with lookup weights of 0, as a run without a backend uses it."""
    return dataclasses.replace(
        theta,
        values=theta.values | dict.fromkeys(LOOKUP, 0.0),
        source=theta.source | {"lookup": "uniform"},
    )


def inputs(ctx: RunContext) -> dict[str, Path]:
    """The files that the stage reads; the lookup table only when there is a backend."""
    files = {
        "m1_variants": ctx.path("m1_variants.parquet"),
        "m1_loci": ctx.path("m1_loci.parquet"),
        "m0_variants": ctx.path("m0_variants.parquet"),
        "m3_context": ctx.path("m3_context.parquet"),
        "m4_variant": ctx.path("m4_variant.parquet"),
        **identity_files(ctx.cfg.reference.bundle),
    }
    if ctx.cfg.sequence.backend != "none":
        files["m2_variant"] = ctx.path("m2_variant.parquet")
    return files


def run(ctx: RunContext) -> StageRecord:
    """Write the three ``m5`` files and return the record, which the caller writes."""
    started = datetime.now(UTC)
    cfg = ctx.cfg
    mode, backend = cfg.prior.mode, cfg.sequence.backend
    files = inputs(ctx)
    if "m2_variant" in files and not files["m2_variant"].is_file():
        raise FileNotFoundError(
            f'm2_variant.parquet is missing: with sequence.backend "{backend}" the lookup '
            "stage must run before m5"
        )
    input_hashes = {name: sha256_file(path) for name, path in files.items()}
    bundle = Bundle(cfg.reference.bundle)
    theta = uniform_theta() if mode == "uniform" else bundle.theta_frozen()
    prior, seed = cfg.prior, cfg.runtime.seed
    m2_variant = None
    if backend == "none":
        theta = _without_lookup(theta)
        # There is no lookup annotation that a weight could be estimated for.
        prior = prior.model_copy(update={"eb_include_lookup": False})
    else:
        m2_variant = ctx.read("m2_variant.parquet", M2_VARIANT)
    m1_variants = ctx.read("m1_variants.parquet", M1_VARIANTS)
    m1_loci, local = ctx.read("m1_loci.parquet", M1_LOCI), read_local(ctx)
    annot = assemble_annotations(m1_variants.filter("is_candidate"), local, m2_variant)
    outcome, warnings = None, list[str]()
    if mode == "eb":
        ctx.log.info("%s: estimating the prior weights from %d loci", STAGE, m1_loci.height)
        outcome = _estimate(m1_variants, m1_loci, annot, local, theta, prior, seed)
        theta, warnings = outcome.theta, _eb_warnings(outcome, prior)
        if cfg.prior.eb_include_lookup and backend == "none":
            warnings.append('prior.eb_include_lookup has no effect with sequence.backend "none"')
        for warning in warnings:
            ctx.log.warning("%s: %s", STAGE, warning)
    result = integrate(
        m1_variants,
        m1_loci,
        ctx.read("m0_variants.parquet", M0_VARIANTS),
        annot,
        theta,
        mode,
        resolve_w(cfg.finemap, cfg.input.trait_type),
        level=cfg.finemap.credible_level,
        threads=cfg.runtime.threads,
        local=local,
    )
    theta_json = result.theta_json | {"bundle_version": bundle.version, "backend": backend}
    if outcome is not None:
        theta_json |= _eb_json(outcome, result.loci, prior, seed)
    ctx.write(POSTERIOR_OUTPUT, result.posterior, M5_POSTERIOR)
    ctx.write(LOCI_OUTPUT, result.loci, M5_LOCI)
    ctx.write_json(THETA_OUTPUT, theta_json)
    return make_stage_record(
        STAGE,
        ctx.run_dir,
        input_hashes=input_hashes,
        config_hash=config_hash(cfg, SECTIONS),
        outputs=[POSTERIOR_OUTPUT, LOCI_OUTPUT, THETA_OUTPUT],
        rows={POSTERIOR_OUTPUT: result.posterior.height, LOCI_OUTPUT: result.loci.height},
        warnings=warnings,
        started=started,
    )
