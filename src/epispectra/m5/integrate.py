"""The final posterior over the candidates with its evidence ledger: stage ``m5``.

The posterior is computed on the candidates of pass 1. The uniform-prior baseline
(``alpha_uniform`` and the columns named after it) always refers to the whole window.

With ``finemap.method: susie_rss`` a locus that pass 1 did not flag ``ld_missing`` is fitted
with SuSiE a second time, under the full prior score (lookup terms of 0 for a variant that is
no candidate). Its posterior row of a variant is that of the effect with the variant's largest
alpha, its ``pip`` combines the effects, and ``m5_effects`` holds them. The checks of W and of
the weights are defined for a single signal and are not made there.

In mode "eb" the local weights are first estimated from the loci of the run itself, by
``m5.estimate``, which gives the frozen weights back when a check of the estimate fails.
"""

import dataclasses
import math
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
import polars as pl
from numpy.typing import NDArray
from scipy.stats import norm

from epispectra.bundle.manifest import identity_files
from epispectra.bundle.reader import Bundle
from epispectra.config import config_hash
from epispectra.core.candidates import excluded_mass_bound
from epispectra.core.diagnostics import (
    THETA_FACTORS,
    W_FACTORS,
    close_competitor,
    prior_dominated,
    top_stable_under_theta,
    top_stable_under_w,
)
from epispectra.core.eb import start_offsets
from epispectra.core.posterior import credible_set, make_ledger, prior_score
from epispectra.core.theta import ANNOTATIONS, BOUNDS, LOCAL, LOOKUP, Theta, uniform_theta
from epispectra.m1.finemap import (
    COVERAGE_LOW,
    ld_loader,
    locus_slices,
    made_by_dry_run,
    mass_outside,
    read_local,
    resolve_w,
    window_statistics,
    with_local,
)
from epispectra.m1.susie_path import (
    AlignedLocus,
    effect_credible_sets,
    effect_ledger,
    fit_locus,
    ld_inputs,
    pip_from_alpha,
)
from epispectra.m5.estimate import (
    estimate_from_tables,
    local_posterior,
    outcome_json,
    outcome_warnings,
    window_batch,
)
from epispectra.pipeline import RunContext
from epispectra.provenance import StageRecord, make_stage_record, sha256_file
from epispectra.schemas import (
    M0_VARIANTS,
    M1_LOCI,
    M1_VARIANTS,
    M2_VARIANT,
    M5_EFFECTS,
    M5_LOCI,
    M5_LOCI_SUSIE,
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
EFFECTS_OUTPUT = "m5_effects.parquet"  # of finemap.method "susie_rss" only

_TOLERANCE = 1e-9
_MAX_NAMED = 10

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
class IntegrateOutputs:
    posterior: pl.DataFrame  # M5_POSTERIOR, one row per candidate
    loci: pl.DataFrame  # M5_LOCI
    theta_json: dict[str, Any]
    effects: pl.DataFrame | None = None  # M5_EFFECTS; None without SuSiE
    warnings: tuple[str, ...] = ()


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
    log_bf: _Floats
    contrib: _Floats  # (n, annotations)
    log_z: _Floats  # of the locus, or of the effect of the row
    log_alpha: _Floats
    alpha: _Floats
    pip: _Floats
    in_cs: NDArray[np.bool_]
    in_cs_uniform: NDArray[np.bool_]
    close_competitor: NDArray[np.bool_]
    prior_dominated: NDArray[np.bool_]
    residual: float  # the largest error of the ledger and of the sum of alpha
    cs_size_uniform: int
    top_uniform: int  # row of the window table
    bound: float | None  # None for a SuSiE locus without a kept effect
    uniform_outside: float
    w_stable: bool | None  # None for a locus fitted with SuSiE
    theta_stable: bool | None
    susie: "_SusieResult | None" = None
    # None: whether the top variant of the locus differs from ``top_uniform``.
    prior_changed_top: bool | None = None


@dataclass(frozen=True)
class _SusieResult:
    """What a locus fitted with SuSiE has besides."""

    effect: NDArray[np.int64]  # of each row, 1-based; 0 where no effect was found
    effects: pl.DataFrame  # M5_EFFECTS
    columns: dict[str, float | int | None]  # M5_LOCI_SUSIE
    converged: bool


def _by_rank(alpha: _Floats, id_rank: NDArray[np.int64]) -> NDArray[np.int64]:
    """The order of falling ``alpha``; ties by variant ID."""
    return np.lexsort((id_rank, -alpha))


def uniform_credible_set(
    alpha_uniform: _Floats, id_rank: NDArray[np.int64], level: float
) -> tuple[NDArray[np.int64], NDArray[np.bool_]]:
    """The rank order and the credible set of the uniform posterior of a whole window.

    ``id_rank`` is the order of the variant IDs, which settles equal values. The mask is
    in the order of ``alpha_uniform``.
    """
    order = _by_rank(alpha_uniform, id_rank)
    mask = np.zeros(alpha_uniform.shape, dtype=np.bool_)
    mask[order] = credible_set(alpha_uniform[order], level)
    return order, mask


def _integrate_locus(
    window: _Window, candidates: _Candidates, theta: Theta, w: float, level: float
) -> _LocusResult:
    ledger = make_ledger(candidates.log_bf, candidates.a, theta.vector())
    alpha = np.exp(ledger.log_alpha)
    chosen = np.flatnonzero(window.is_candidate)
    order = _by_rank(alpha, window.id_rank[chosen])
    ranked = alpha[order]

    uniform_order, in_cs_uniform = uniform_credible_set(window.alpha_uniform, window.id_rank, level)

    # In rank order, so that the top variant of equal ones is the same everywhere.
    log_bf, a = candidates.log_bf[order], candidates.a[order]
    score = ledger.contrib[order].sum(axis=1)
    m_out = mass_outside(window.alpha_local, window.is_candidate)
    return _LocusResult(
        rows=window.first + chosen[order],
        places=order,
        log_bf=log_bf,
        contrib=ledger.contrib[order],
        log_z=np.full(order.size, ledger.log_z),
        log_alpha=ledger.log_alpha[order],
        alpha=ranked,
        pip=ranked,  # one signal per locus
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


def _integrate_susie(
    locus_id: str,
    window: _Window,
    candidates: _Candidates,
    theta: Theta,
    level: float,
    aligned: AlignedLocus,
    local: _Floats,
    variant_ids: pl.Series,
) -> _LocusResult:
    """As ``_integrate_locus``, with the signals of SuSiE. ``local`` holds the local
    annotations and ``variant_ids`` the IDs of all variants of the window."""
    contrib = candidates.a * theta.vector()
    chosen = np.flatnonzero(window.is_candidate)
    score = prior_score(local, theta.vector(LOCAL))
    score[chosen] = contrib.sum(axis=1)  # the other variants have no lookup terms

    size = window.is_candidate.size
    place = np.full(size, -1)  # of each window row in the order of the LD matrix
    place[aligned.rows] = np.arange(aligned.rows.size)
    at = place[chosen]
    if (at < 0).any():
        raise RuntimeError(
            f"locus {locus_id}: {int((at < 0).sum())} candidates are not covered by the LD "
            "file, which has changed since pass 1: run m1_pass1 again"
        )
    fit = fit_locus(aligned, score[aligned.rows], locus_id, mismatch=True)
    alphas = np.exp(fit.log_alpha)
    kept = np.flatnonzero(fit.keep)
    sets = effect_credible_sets(alphas[kept], aligned.r, level)
    in_set = np.zeros(aligned.rows.size, dtype=np.bool_)
    for found in sets:
        if found["kept"]:
            in_set[found["members"]] = True

    # The main effect of a candidate: the kept one with its largest alpha. With no kept
    # effect, the largest of all, whose terms are then those of the prior alone.
    pool = kept if kept.size else np.arange(fit.keep.size)
    main = pool[np.argmax(alphas[np.ix_(pool, at)], axis=0)]
    alpha = alphas[main, at]
    pip = pip_from_alpha(alphas, fit.keep)[at]
    order = np.lexsort((window.id_rank[chosen], -alpha, -pip))
    main, alpha, pip, at = main[order], alpha[order], pip[order], at[order]
    log_bf, log_z = fit.lbf[main, at], fit.log_z[main]
    log_alpha = fit.log_alpha[main, at]
    contrib = contrib[order]
    effect = main + 1 if kept.size else np.zeros_like(main)

    competitor = np.zeros(alpha.shape, dtype=np.bool_)
    for number in np.unique(main):  # variants compete for one signal, not across signals
        own = np.flatnonzero(main == number)
        competitor[own] = close_competitor(alpha[own])

    uniform_order, in_cs_uniform = uniform_credible_set(window.alpha_uniform, window.id_rank, level)
    # Over the kept effects, what lies outside the candidates of the window.
    outside = ~window.is_candidate[aligned.rows]
    m_out = float(max(alphas[e][outside].sum() for e in kept)) if kept.size else None
    # "Without the prior" is judged inside an effect, with the fit held fixed: under equal
    # prior weights its alpha is the softmax of its log Bayes factors.
    flat = np.exp(effect_ledger(fit.lbf, np.zeros(aligned.rows.size))[0])
    ids = window.id_rank[aligned.rows]
    changed = any(_by_rank(fit.log_alpha[e], ids)[0] != _by_rank(fit.lbf[e], ids)[0] for e in kept)
    identity = np.abs(log_bf + contrib.sum(axis=1) - log_z - log_alpha).max(initial=0.0)
    residual = np.maximum(identity, np.abs(alphas.sum(axis=1) - 1.0).max())

    # The rows of m5_effects: of each kept effect the candidates and the members of its set.
    parts = [_effects_table(locus_id, variant_ids[:0], [], 0, fit.log_z, None)]
    for number, found in zip(kept.tolist(), sets, strict=True):
        wanted = np.union1d(place[chosen], found["members"]).astype(np.int64)
        wanted = wanted[np.argsort(aligned.rows[wanted])]  # in window order
        parts.append(
            _effects_table(
                locus_id,
                variant_ids.gather(aligned.rows[wanted]),
                [
                    fit.lbf[number, wanted],
                    fit.log_alpha[number, wanted],
                    alphas[number, wanted],
                    np.isin(wanted, found["members"]),
                ],
                number,
                fit.log_z,
                found["purity"],
            )
        )
    columns: dict[str, float | int | None] = {
        "ld_z_lambda": fit.ld_z_lambda,
        "alpha_outside_max": m_out,
        "n_effects": int(kept.size),
        "n_no_ld": aligned.n_no_ld,
        "n_no_direction": aligned.n_no_direction,
        "alpha_max_abs_diff": fit.alpha_max_abs_diff,
    }
    return _LocusResult(
        rows=window.first + chosen[order],
        places=order,
        log_bf=log_bf,
        contrib=contrib,
        log_z=log_z,
        log_alpha=log_alpha,
        alpha=alpha,
        pip=pip,
        in_cs=in_set[at],
        in_cs_uniform=in_cs_uniform[chosen[order]],
        close_competitor=competitor,
        # With no kept effect every PIP is 0, and there is no posterior to judge.
        prior_dominated=prior_dominated(alpha, flat[main, at]) & bool(kept.size),
        residual=float(residual),
        cs_size_uniform=int(in_cs_uniform.sum()),
        top_uniform=window.first + int(uniform_order[0]),
        bound=m_out,
        uniform_outside=mass_outside(window.alpha_uniform, window.is_candidate),
        w_stable=None,
        theta_stable=None,
        susie=_SusieResult(effect, pl.concat(parts), columns, fit.converged),
        prior_changed_top=changed,
    )


_EFFECTS_SCHEMA: dict[str, type[pl.DataType]] = {
    "locus_id": pl.String,
    "effect": pl.UInt32,
    "variant_id": pl.String,
    "lbf": pl.Float64,
    "log_z": pl.Float64,
    "log_alpha": pl.Float64,
    "alpha": pl.Float64,
    "in_cs": pl.Boolean,
    "cs_purity": pl.Float64,
}


def _effects_table(
    locus_id: str,
    variant_ids: pl.Series,
    values: list[NDArray[Any]],
    number: int,
    log_z: _Floats,
    purity: float | None,
) -> pl.DataFrame:
    """The ``M5_EFFECTS`` rows of one effect. ``values`` are lbf, log_alpha, alpha and
    in_cs; empty for a table of no rows."""
    n = variant_ids.len()
    lbf, log_alpha, alpha, in_cs = values or [np.zeros(0)] * 3 + [np.zeros(0, dtype=np.bool_)]
    return pl.DataFrame(
        {
            "locus_id": [locus_id] * n,
            "effect": np.full(n, number + 1),
            "variant_id": variant_ids.to_list(),
            "lbf": lbf,
            "log_z": np.full(n, log_z[number]) if n else np.zeros(0),
            "log_alpha": log_alpha,
            "alpha": alpha,
            "in_cs": in_cs,
            "cs_purity": np.full(n, purity) if n else np.zeros(0),
        },
        schema=_EFFECTS_SCHEMA,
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
    contrib = _stack([r.contrib for r in results], np.zeros((0, len(ANNOTATIONS))))
    alpha = _stack([r.alpha for r in results], floats)
    table = pl.concat(
        [
            m1_variants[rows].select("locus_id", "variant_id", "alpha_uniform"),
            candidates[own].select(*ANNOTATIONS, "backend_missing", "direction_ambiguous"),
        ],
        how="horizontal",
    ).with_columns(
        *(pl.Series(f"contrib_{name}", contrib[:, i]) for i, name in enumerate(ANNOTATIONS)),
        pl.Series("prior_score", contrib.sum(axis=1)),
        pl.Series("log_bf", _stack([r.log_bf for r in results], floats)),
        pl.Series("log_z_locus", _stack([r.log_z for r in results], floats)),
        pl.Series("log_alpha", _stack([r.log_alpha for r in results], floats)),
        pl.Series("alpha", alpha),
        pl.Series("pip", _stack([r.pip for r in results], floats)),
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
    return table.with_columns(flags=flags.list.drop_nulls())


def _locus_flags(result: _LocusResult, lowered: bool, susie_run: bool) -> list[str]:
    single = result.susie is None
    present = {
        "coverage_low": result.bound is not None and result.bound > COVERAGE_LOW,
        "coverage_lowered": lowered,
        "ld_missing": susie_run and single,
        "single_signal_assumed": single,
        "theta_sensitive": result.theta_stable is False,
        "w_sensitive": result.w_stable is False,
    }
    return sorted(name for name, holds in present.items() if holds)


def _loci_table(
    m1_variants: pl.DataFrame,
    m1_loci: pl.DataFrame,
    results: Sequence[_LocusResult],
    susie_run: bool,
) -> pl.DataFrame:
    """The ``M5_LOCI`` table, in the order of ``m1_loci``; with ``susie_run`` also the
    ``M5_LOCI_SUSIE`` columns."""
    ids = m1_variants["variant_id"]
    top = ids.gather([int(r.rows[0]) for r in results])
    top_uniform = ids.gather([r.top_uniform for r in results])
    # The log of the survival function, so that a tiny p does not underflow.
    log_p = np.asarray(norm.logsf(np.abs(m1_loci["lead_z"].to_numpy()))) + math.log(2)
    lowered = ["coverage_lowered" in flags for flags in m1_loci["flags"].to_list()]
    table = m1_loci.with_columns(
        pl.Series("excluded_mass_bound", [r.bound for r in results], dtype=pl.Float64),
        pl.Series("uniform_mass_outside", [r.uniform_outside for r in results], dtype=pl.Float64),
        pl.Series("lead_neg_log10_p", -log_p / math.log(10), dtype=pl.Float64),
        pl.Series("cs95_size", [int(r.in_cs.sum()) for r in results], dtype=pl.UInt32),
        pl.Series("cs95_size_uniform", [r.cs_size_uniform for r in results], dtype=pl.UInt32),
        top.alias("top_variant"),
        top_uniform.alias("top_variant_uniform"),
        pl.Series(
            "prior_changed_top",
            [
                differs if r.prior_changed_top is None else r.prior_changed_top
                for r, differs in zip(results, (top != top_uniform).to_list(), strict=True)
            ],
            dtype=pl.Boolean,
        ),
        pl.Series("w_stable", [r.w_stable for r in results], dtype=pl.Boolean),
        pl.Series("theta_stable", [r.theta_stable for r in results], dtype=pl.Boolean),
        pl.Series(
            "flags",
            [_locus_flags(r, low, susie_run) for r, low in zip(results, lowered, strict=True)],
            dtype=pl.List(pl.String),
        ),
    ).select(M5_LOCI)
    if not susie_run:
        return table
    counts = ("n_effects", "n_no_ld", "n_no_direction")
    return table.with_columns(
        pl.Series(
            name,
            [None if r.susie is None else r.susie.columns[name] for r in results],
            dtype=pl.UInt32 if name in counts else pl.Float64,
        )
        for name in M5_LOCI_SUSIE
    )


def _to_fit(
    m1_variants: pl.DataFrame, m1_loci: pl.DataFrame, local: pl.DataFrame | None
) -> tuple[set[str], _Floats]:
    """The loci of a ``susie_rss`` run that are fitted, which are those without the flag
    ``ld_missing``, and the local annotations of every window variant."""
    assert local is not None  # checked by integrate
    loci = m1_loci.select("locus_id", "flags").iter_rows()
    fitted = {locus_id for locus_id, flags in loci if "ld_missing" not in flags}
    table = with_local(m1_variants.select("variant_id"), local)
    return fitted, table.select(LOCAL).to_numpy()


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
    susie: Callable[[str, slice], AlignedLocus | None] | None = None,
) -> IntegrateOutputs:
    """The posterior of the candidates, the locus summary and the weights behind them.

    ``annot`` is the output of ``assemble_annotations`` for the candidates. Mode "uniform"
    sets every weight to 0, whatever ``theta`` is. Mode "fixed" uses ``theta``, whose local
    weights must be those of pass 1; without a lookup backend the caller sets its lookup
    weights to 0. Mode "eb" uses ``theta`` too, as ``m5.estimate`` gives it, and needs
    ``local``, the local annotations of every variant of ``m1_variants``, because its local
    weights can differ from those of pass 1.

    ``excluded_mass_bound`` takes the mass outside the candidates of the window-wide
    posterior under the local weights used here, and the sum of the lookup weights used
    here. In mode "uniform" it is therefore ``uniform_mass_outside``.

    With ``susie``, which loads the aligned LD matrix of a locus, the loci without the flag
    ``ld_missing`` are fitted with SuSiE, one after the other so that only one matrix is in
    memory. It needs ``local``.

    Raises ``RuntimeError`` naming the loci whose ledger or ``alpha`` sum is off by more
    than 1e-9. The number of threads does not change the result.
    """
    if mode == "eb" and local is None:
        raise ValueError('mode "eb" needs the local annotations of the window')
    if susie is not None and local is None:
        raise ValueError("SuSiE needs the local annotations of the window")
    if mode == "uniform":
        theta = uniform_theta()
    slices = locus_slices(m1_variants)
    locus_ids: list[str] = m1_loci["locus_id"].to_list()
    if set(slices) != set(locus_ids):
        raise ValueError("m1_variants and m1_loci do not hold the same loci")
    candidates = _candidate_table(m1_variants, m0, annot)

    is_candidate = m1_variants["is_candidate"].to_numpy()
    before = start_offsets(is_candidate)
    alpha_uniform = m1_variants["alpha_uniform"].to_numpy()
    if mode == "uniform":
        alpha_local = alpha_uniform
    elif mode == "eb" and local is not None:
        alpha_local = local_posterior(window_batch(m1_variants, local), theta)
    else:
        alpha_local = m1_variants["alpha_pass1"].to_numpy()
    id_rank = m1_variants["variant_id"].rank("ordinal").cast(pl.Int64).to_numpy()
    a = candidates.select(ANNOTATIONS).to_numpy()
    log_bf, z, v = (candidates[name].to_numpy() for name in ("log_bf", "z", "v"))

    fitted, annotations = _to_fit(m1_variants, m1_loci, local) if susie else (set[str](), None)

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
        mine = _Candidates(log_bf[own], a[own], z[own], v[own])
        if locus_id not in fitted:
            return _integrate_locus(window, mine, theta, w, level)
        assert susie is not None and annotations is not None
        aligned = susie(locus_id, rows)
        if aligned is None:
            raise RuntimeError(
                f"locus {locus_id}: its LD file no longer covers it as in pass 1: run "
                "m1_pass1 again"
            )
        return _integrate_susie(
            locus_id,
            window,
            mine,
            theta,
            level,
            aligned,
            annotations[rows],
            m1_variants["variant_id"][rows],
        )

    with ThreadPoolExecutor(max_workers=threads) as pool:
        single = [locus_id for locus_id in locus_ids if locus_id not in fitted]
        done = dict(zip(single, pool.map(one, single), strict=True))
    done |= {locus_id: one(locus_id) for locus_id in locus_ids if locus_id in fitted}
    results = [done[locus_id] for locus_id in locus_ids]
    _check(locus_ids, results)
    starts = [int(before[slices[locus_id].start]) for locus_id in locus_ids]
    loci = _loci_table(m1_variants, m1_loci, results, susie is not None)
    posterior = _posterior_table(m1_variants, candidates, starts, results)
    effects, warnings = None, list[str]()
    if susie is None:
        posterior = posterior.select(M5_POSTERIOR)
    else:
        posterior, effects, warnings = _susie_tables(posterior, locus_ids, results)
    intervals = theta.intervals
    return IntegrateOutputs(
        posterior=posterior,
        loci=loci,
        effects=effects,
        warnings=tuple(warnings),
        theta_json={
            "mode": mode,
            "theta": {name: theta.values[name] for name in ANNOTATIONS},
            "source": dict(theta.source),
            "version": theta.version,
            "intervals": None if intervals is None else {k: list(v) for k, v in intervals.items()},
            "constraints": {name: list(BOUNDS[name]) for name in ANNOTATIONS},
            "sensitivity": _sensitivity(loci),
            "w": w,
        },
    )


def _susie_tables(
    posterior: pl.DataFrame, locus_ids: Sequence[str], results: Sequence[_LocusResult]
) -> tuple[pl.DataFrame, pl.DataFrame, list[str]]:
    """The posterior table with its ``effect`` column, ``m5_effects`` and the warnings."""
    numbers = _stack(
        [np.zeros(r.rows.size, np.int64) if r.susie is None else r.susie.effect for r in results],
        np.zeros(0, dtype=np.int64),
    )
    effect = pl.lit(pl.Series(numbers))
    table = posterior.select(
        *M5_POSTERIOR, effect=pl.when(effect > 0).then(effect).cast(pl.UInt32)
    )
    empty = pl.DataFrame(schema=_EFFECTS_SCHEMA)
    effects = pl.concat([empty, *(r.susie.effects for r in results if r.susie is not None)])
    warnings: list[str] = []
    for locus_id, result in zip(locus_ids, results, strict=True):
        if result.susie is None:
            continue
        if not result.susie.converged:
            warnings.append(f"locus {locus_id}: susie_rss did not converge")
        if not result.susie.columns["n_effects"]:
            warnings.append(f"locus {locus_id}: susie_rss found no effect, so every PIP is 0")
    return table, effects, warnings


def _sensitivity(loci: pl.DataFrame) -> dict[str, Any]:
    """Of how many loci the top variant changes when the weights, or W, are multiplied.

    ``n_loci`` counts those where this is checked, which are the single-signal loci."""
    return {
        "n_loci": loci["theta_stable"].count(),
        "theta": {
            "factors": list(THETA_FACTORS),
            "n_top_changed": int((~loci["theta_stable"]).sum()),
        },
        "w": {"factors": list(W_FACTORS), "n_top_changed": int((~loci["w_stable"]).sum())},
    }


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
    cfg = ctx.cfg.finemap
    if cfg.method == "susie_rss" and cfg.ld_dir is not None and files["m1_loci"].is_file():
        files |= ld_inputs(cfg.ld_dir, pl.read_parquet(files["m1_loci"])["locus_id"].to_list())
    return files


def _write_effects(
    ctx: RunContext, effects: pl.DataFrame | None, outputs: list[str], rows: dict[str, int]
) -> None:
    """Write ``m5_effects.parquet`` of a ``susie_rss`` run and enter it in the record."""
    if effects is None:
        return
    ctx.write(EFFECTS_OUTPUT, effects, M5_EFFECTS)
    outputs.append(EFFECTS_OUTPUT)
    rows[EFFECTS_OUTPUT] = effects.height


def run(ctx: RunContext) -> StageRecord:
    """Write the ``m5`` files and return the record, which the caller writes."""
    started = datetime.now(UTC)
    cfg = ctx.cfg
    mode, backend = cfg.prior.mode, cfg.sequence.backend
    susie_run = cfg.finemap.method == "susie_rss"
    if susie_run and made_by_dry_run(ctx):
        raise RuntimeError("the candidates are those of a dry run: run m1_pass1 again")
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
    else:
        m2_variant = ctx.read("m2_variant.parquet", M2_VARIANT)
    m1_variants = ctx.read("m1_variants.parquet", M1_VARIANTS)
    m1_loci, local = ctx.read("m1_loci.parquet", M1_LOCI), read_local(ctx)
    annot = assemble_annotations(m1_variants.filter("is_candidate"), local, m2_variant)
    outcome, warnings = None, list[str]()
    if mode == "eb":
        ctx.log.info("%s: estimating the prior weights from %d loci", STAGE, m1_loci.height)
        if prior.eb_include_lookup and annot["backend_missing"].all():
            # There is no lookup score that a weight could be estimated from.
            prior = prior.model_copy(update={"eb_include_lookup": False})
            warnings.append(
                "prior.eb_include_lookup has no effect: no candidate has a lookup score"
            )
        outcome = estimate_from_tables(m1_variants, m1_loci, annot, local, theta, prior, seed)
        theta = outcome.theta
        warnings += outcome_warnings(outcome)
        for warning in warnings:
            ctx.log.warning("%s: %s", STAGE, warning)
    m0 = ctx.read("m0_variants.parquet", M0_VARIANTS)
    susie = None
    if susie_run:
        # The loci without a fit were logged in pass 1, so a problem here is an error.
        susie = ld_loader(ctx, window_statistics(m1_variants, m0), m1_loci, [])
    result = integrate(
        m1_variants,
        m1_loci,
        m0,
        annot,
        theta,
        mode,
        resolve_w(cfg.finemap, cfg.input.trait_type),
        level=cfg.finemap.credible_level,
        threads=cfg.runtime.threads,
        local=local,
        susie=susie,
    )
    theta_json = result.theta_json | {"bundle_version": bundle.version, "backend": backend}
    if outcome is not None:
        theta_json |= outcome_json(outcome, m1_loci.height, cfg.prior, seed)
    for warning in result.warnings:
        ctx.log.warning("%s: %s", STAGE, warning)
    warnings += result.warnings
    ctx.write(POSTERIOR_OUTPUT, result.posterior, M5_POSTERIOR)
    ctx.write(LOCI_OUTPUT, result.loci, M5_LOCI)
    ctx.write_json(THETA_OUTPUT, theta_json)
    outputs = [POSTERIOR_OUTPUT, LOCI_OUTPUT, THETA_OUTPUT]
    rows = {POSTERIOR_OUTPUT: result.posterior.height, LOCI_OUTPUT: result.loci.height}
    _write_effects(ctx, result.effects, outputs, rows)
    return make_stage_record(
        STAGE,
        ctx.run_dir,
        input_hashes=input_hashes,
        config_hash=config_hash(cfg, SECTIONS),
        outputs=outputs,
        rows=rows,
        warnings=warnings,
        started=started,
    )
