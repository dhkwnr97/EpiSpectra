# The test bodies from the task brief are kept verbatim and leave parameters unannotated.
# pyright: reportMissingParameterType=false, reportUnknownParameterType=false
# pyright: reportUnknownArgumentType=false, reportUnknownVariableType=false
# pyright: reportArgumentType=false, reportOptionalSubscript=false, reportOptionalOperand=false
# pyright: reportOptionalMemberAccess=false, reportUnknownLambdaType=false
"""Mode "eb": the estimate, its checks and the fallbacks, and what the stage records."""

import dataclasses
import math

import numpy as np
import pytest

import epispectra.m5.integrate as m5
from epispectra.config import PriorConfig
from epispectra.core.eb import LocusBatch
from epispectra.core.theta import ANNOTATIONS, BOUNDS, LOCAL, LOOKUP, PRESPECIFIED
from epispectra.m5.integrate import estimate_eb
from tests.m5.conftest import CHROMS_60, eb_case

EB = PriorConfig(mode="eb")


def test_eb_keeps_lookup_weights(eb_inputs):                          # spec test 13
    out = estimate_eb(**eb_inputs, cfg=PriorConfig(mode="eb"), seed=1)
    assert out.used == "eb" and all(out.theta.values[k] == PRESPECIFIED[k] for k in LOOKUP)
    assert out.theta.source == {"local": "eb", "lookup": "prespecified"} and set(out.theta.intervals) == set(LOCAL)


def test_eb_include_lookup_moves_within_bounds(eb_inputs):
    out = estimate_eb(**eb_inputs, cfg=PriorConfig(mode="eb", eb_include_lookup=True), seed=1)
    assert 0.0 <= out.theta.values["ag_impact"] <= math.log(10) and 0.0 <= out.theta.values["ag_x_ctx"] <= math.log(2)
    assert out.theta.source["lookup"] == "eb"


def test_estimation_skips_holdout_chromosomes(eb_inputs):
    chroms = ["chr8"] * 10 + ["chr22"] * 5 + ["chr1"] * 45
    out = estimate_eb(**{**eb_inputs, "locus_chroms": chroms}, cfg=PriorConfig(mode="eb"), seed=1)
    assert out.n_loci_est == 45 and set(out.holdout) == {"uniform", "fixed", "eb"}


def test_too_few_loci_falls_back(eb_inputs_29_loci):
    out = estimate_eb(**eb_inputs_29_loci, cfg=PriorConfig(mode="eb"), seed=1)
    assert (out.used, out.reason, out.fit) == ("fixed", "too_few_loci", None) and out.theta.values == eb_inputs_29_loci["theta_frozen"].values


def test_reverts_when_holdout_is_worse_than_uniform(eb_inputs_adversarial_holdout):
    # 추정용 locus에서는 annotation이 causal을 가리키고 holdout locus에서는 반대로 심는다
    out = estimate_eb(**eb_inputs_adversarial_holdout, cfg=PriorConfig(mode="eb"), seed=1)
    assert (out.used, out.reason) == ("fixed", "holdout_worse_than_uniform") and out.holdout["eb"] < out.holdout["uniform"]


def test_reverts_on_coverage_bound(eb_inputs_tight_candidates):
    out = estimate_eb(**eb_inputs_tight_candidates, cfg=PriorConfig(mode="eb"), seed=1)
    assert (out.used, out.reason) == ("fixed", "coverage_bound") and out.frac_bound_over > 0.10


# --- a second route, in plain NumPy ------------------------------------------------


def _loci(batch):
    """``(log_bf, a)`` of each locus."""
    ends = zip(batch.offsets[:-1], batch.offsets[1:], strict=True)
    return [(batch.log_bf[i:j], batch.a[i:j]) for i, j in ends]


def _log_marginal(log_bf, a, theta):
    """``log(sum_j pi_j BF_j)``, with the largest Bayes factor taken out of the sum."""
    prior = np.exp(a @ theta)
    prior /= prior.sum()
    return log_bf.max() + math.log(float(np.sum(prior * np.exp(log_bf - log_bf.max()))))


def _bound(log_bf, a, inside, local, r):
    """The excluded-mass bound of one locus from its window."""
    weight = np.exp(a @ local + log_bf - log_bf.max())
    left = weight[~inside].sum() / weight.sum()
    return left * math.exp(r) / (left * math.exp(r) + 1 - left)


@pytest.mark.parametrize("include_lookup", [False, True])
def test_every_number_agrees_with_a_second_route(monkeypatch, include_lookup):
    # Three loci to estimate from and two held out, of twelve variants each.
    monkeypatch.setattr(m5, "MIN_EB_LOCI", 3)
    chroms = ["chr8", "chr1", "chr2", "chr22", "chrX"]
    args = eb_case(chroms, n_variants=12)
    frozen = args["theta_frozen"].vector()
    cfg = PriorConfig(mode="eb", ridge_lambda=0.5, eb_include_lookup=include_lookup)
    out = estimate_eb(**args, cfg=cfg, seed=1)
    theta = np.array([out.fit.theta[name] for name in ANNOTATIONS])
    n_free = 5 if include_lookup else 3
    est = [locus for locus, c in zip(_loci(args["cand"]), chroms, strict=True) if c not in ("chr8", "chr22")]

    def objective(free):
        full = np.concatenate([free, frozen[n_free:]])
        return sum(_log_marginal(b, a, full) for b, a in est) - 0.5 / 2 * float(free @ free)

    # Every locus has a choice between candidates, and the estimate is not trivial.
    assert np.diff(args["cand"].offsets).min() >= 2 and np.abs(theta[:3]).min() > 0.01
    assert out.n_loci_est == 3 and np.array_equal(theta[n_free:], frozen[n_free:])
    assert out.fit.objective == pytest.approx(objective(theta[:n_free]), rel=1e-12)
    # No allowed point near the estimate or anywhere in the box is better.
    low, high = np.array([BOUNDS[name] for name in ANNOTATIONS[:n_free]]).T
    rng = np.random.default_rng(0)
    near = np.clip(theta[:n_free] + rng.normal(0, 0.05, (300, n_free)), low, high)
    for point in [*near, *rng.uniform(low, high, (2000, n_free))]:
        assert objective(point) <= out.fit.objective + 1e-10

    unseen = [_loci(args["cand"])[i] for i in (0, 3)]
    for name, weights in (("uniform", np.zeros(5)), ("fixed", frozen), ("eb", theta)):
        mean = np.mean([_log_marginal(b, a, weights) for b, a in unseen])
        assert out.holdout[name] == pytest.approx(mean, rel=1e-12)

    inside = args["pass1_candidate"].reshape(5, 12)
    bounds = [
        _bound(b, a, here, theta[:3], theta[3:].sum())
        for (b, a), here in zip(_loci(args["window_local"]), inside, strict=True)
    ]
    assert m5._bounds(args["window_local"], args["pass1_candidate"], dataclasses.replace(args["theta_frozen"], values=out.fit.theta)) == pytest.approx(bounds, rel=1e-9)  # pyright: ignore[reportPrivateUsage]
    assert max(bounds) > 0.01 and out.frac_bound_over == np.mean(np.array(bounds) > 0.05)


def test_intervals_are_quantiles_of_200_refits_of_the_estimation_loci(eb_inputs):
    out = estimate_eb(**eb_inputs, cfg=PriorConfig(mode="eb", ridge_lambda=4.0), seed=7)
    est = [x for x, c in zip(_loci(eb_inputs["cand"]), CHROMS_60, strict=True) if c not in ("chr8", "chr22")]
    fixed = {k: PRESPECIFIED[k] for k in LOOKUP}
    starts = [dict.fromkeys(LOCAL, 0.0), {k: PRESPECIFIED[k] for k in LOCAL}]
    rng = np.random.default_rng(7)
    refits = []
    for _ in range(200):
        drawn = [est[i] for i in rng.integers(0, len(est), len(est))]
        batch = LocusBatch(
            np.concatenate([b for b, _ in drawn]),
            np.concatenate([a for _, a in drawn]),
            np.cumsum([0, *(b.size for b, _ in drawn)]),
            ANNOTATIONS,
        )
        fit = m5.fit_theta(batch, LOCAL, fixed, starts, 4.0)
        refits.append([fit.theta[k] for k in LOCAL])
    low, high = np.quantile(refits, [0.025, 0.975], axis=0)
    for i, name in enumerate(LOCAL):
        assert out.theta.intervals[name] == pytest.approx((low[i], high[i]), abs=1e-4)
        assert out.theta.intervals[name][0] <= out.theta.values[name] <= out.theta.intervals[name][1]


# --- the rules -------------------------------------------------------------------


def test_held_out_loci_do_not_touch_the_estimate(eb_inputs, eb_inputs_adversarial_holdout):
    # Same estimation loci up to the first held-out one, other held-out loci.
    a, b = (estimate_eb(**x, cfg=EB, seed=1) for x in (eb_inputs, eb_inputs_adversarial_holdout))
    assert CHROMS_60.index("chr8") == 45
    assert a.fit == b.fit and a.holdout != b.holdout


@pytest.mark.parametrize(("n_loci", "used"), [(29, "fixed"), (30, "eb")])
def test_thirty_loci_are_enough_also_without_a_held_out_one(n_loci, used):
    out = estimate_eb(**eb_case(["chr1"] * n_loci), cfg=EB, seed=1)
    assert (out.used, out.n_loci_est, out.holdout) == (used, n_loci, None)
    assert (out.fit is None) == (out.frac_bound_over is None) == (used == "fixed")


def test_a_rejected_estimate_is_kept_for_the_record(eb_inputs_adversarial_holdout, eb_inputs_tight_candidates):
    for args in (eb_inputs_adversarial_holdout, eb_inputs_tight_candidates):
        out = estimate_eb(**args, cfg=EB, seed=1)
        assert out.theta is args["theta_frozen"] and out.fit is not None
        assert out.fit.theta != out.theta.values and out.frac_bound_over is not None


@pytest.mark.parametrize(("n_over", "used"), [(6, "eb"), (7, "fixed")])
def test_more_than_ten_percent_of_all_loci_must_be_over(eb_inputs, monkeypatch, n_over, used):
    bounds = [0.0501] * n_over + [0.05] * (60 - n_over)
    monkeypatch.setattr(m5, "_bounds", lambda *_: bounds)
    out = estimate_eb(**eb_inputs, cfg=EB, seed=1)
    assert (out.used, out.frac_bound_over) == (used, n_over / 60)


@pytest.mark.parametrize(("lower_by", "used"), [(0.0, "eb"), (4e-15, "eb"), (1e-6, "fixed")])
def test_only_rounding_is_forgiven_on_the_held_out_loci(eb_inputs, monkeypatch, lower_by, used):
    # Loci with one candidate have the same value under any weights, apart from rounding.
    values = iter([26.0, 26.0, 26.0 - lower_by])  # uniform, fixed, eb
    monkeypatch.setattr(m5, "mean_log_marginal", lambda *_: next(values))
    assert estimate_eb(**eb_inputs, cfg=EB, seed=1).used == used


def test_the_bound_uses_the_estimate_and_not_the_frozen_weights(eb_inputs, monkeypatch):
    seen = []
    real = m5._bounds  # pyright: ignore[reportPrivateUsage]
    monkeypatch.setattr(m5, "_bounds", lambda w, c, theta: seen.append(theta) or real(w, c, theta))
    out = estimate_eb(**eb_inputs, cfg=EB, seed=1)
    assert [theta.values for theta in seen] == [out.fit.theta] and out.fit.theta != PRESPECIFIED


def test_every_fit_starts_at_zero_and_at_the_frozen_weights(eb_inputs, monkeypatch):
    seen = []

    def spy(name):
        real = getattr(m5, name)

        def call(batch, free, fixed, starts, *args, **kwargs):
            seen.append((tuple(free), fixed, tuple(starts)))
            return real(batch, free, fixed, starts, *args, **kwargs)

        monkeypatch.setattr(m5, name, call)

    spy("fit_theta")
    spy("bootstrap_theta")
    for include, free in ((False, LOCAL), (True, ANNOTATIONS)):
        seen.clear()
        estimate_eb(**eb_inputs, cfg=PriorConfig(mode="eb", eb_include_lookup=include), seed=1)
        fixed = {k: PRESPECIFIED[k] for k in ANNOTATIONS if k not in free}
        starts = (dict.fromkeys(free, 0.0), {k: PRESPECIFIED[k] for k in free})
        assert seen == [(free, fixed, starts)] * 2


def test_the_ridge_penalty_comes_from_the_config(eb_inputs):
    weak, strong = (
        estimate_eb(**eb_inputs, cfg=PriorConfig(mode="eb", ridge_lambda=x), seed=1).fit.theta
        for x in (0.1, 100.0)
    )
    assert all(abs(strong[k]) < abs(weak[k]) for k in LOCAL)


def test_the_seed_moves_the_intervals_only(eb_inputs):
    a, b, c = (estimate_eb(**eb_inputs, cfg=EB, seed=x) for x in (1, 1, 2))
    assert a == b and a.fit == c.fit and a.theta.intervals != c.theta.intervals


def test_inputs_that_do_not_fit_are_errors(eb_inputs):
    chosen = eb_inputs["pass1_candidate"].copy()
    chosen[np.flatnonzero(chosen)[0]] = False
    for change, match in (
        ({"locus_chroms": CHROMS_60[1:]}, "59 chromosomes"),
        ({"pass1_candidate": chosen}, "candidates"),
        ({"pass1_candidate": chosen[1:]}, "one value per variant"),
        ({"cand": eb_inputs["window_local"]}, "annotations"),
    ):
        with pytest.raises(ValueError, match=match):
            estimate_eb(**{**eb_inputs, **change}, cfg=EB, seed=1)
