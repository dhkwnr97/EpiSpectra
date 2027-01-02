# The test bodies from the task brief are kept verbatim and leave parameters unannotated.
# pyright: reportMissingParameterType=false, reportUnknownParameterType=false
# pyright: reportUnknownArgumentType=false, reportUnknownVariableType=false
# pyright: reportArgumentType=false, reportOptionalSubscript=false, reportOptionalOperand=false
# pyright: reportOptionalMemberAccess=false, reportUnknownLambdaType=false
"""Mode "eb": the estimate, its checks and the fallbacks, and what the stage records."""

import dataclasses
import json
import math

import numpy as np
import pytest
from scipy.optimize import brentq
from scipy.stats import ttest_1samp

import epispectra.m5.estimate as m5
from epispectra.config import PriorConfig
from epispectra.core.eb import LocusBatch, fit_theta
from epispectra.core.theta import ANNOTATIONS, BOUNDS, LOCAL, LOOKUP, PRESPECIFIED
from epispectra.m5.estimate import EB_LOOKUP_NOTICE, estimate_eb, outcome_json, outcome_warnings
from tests.m5.conftest import CHROMS_60, eb_case, simulated_loci, two_variant_loci

EB = PriorConfig(mode="eb")
EB_LOOKUP = PriorConfig(mode="eb", eb_include_lookup=True)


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


def _joined(loci, names):
    return LocusBatch(
        np.concatenate([b for b, _ in loci]),
        np.concatenate([a for _, a in loci]),
        np.cumsum([0, *(b.size for b, _ in loci)]),
        names,
    )


def _assert_best(objective, found, value, names):
    """No allowed point near ``found`` or anywhere in the box is better than ``value``."""
    low, high = np.array([BOUNDS[name] for name in names]).T
    rng = np.random.default_rng(0)
    near = np.clip(found + rng.normal(0, 0.05, (300, len(names))), low, high)
    for point in [*near, *rng.uniform(low, high, (2000, len(names)))]:
        assert objective(point) <= value + 1e-10


def _assert_paired_t_test(test, differences):
    expected = ttest_1samp(differences, 0.0, alternative="less")
    n = len(differences)
    assert (test.n_loci, test.df) == (n, n - 1)
    assert test.mean_diff == pytest.approx(np.mean(differences), rel=1e-9)
    assert test.se == pytest.approx(np.std(differences, ddof=1) / math.sqrt(n), rel=1e-9)
    assert (test.t, test.p) == pytest.approx(tuple(expected), rel=1e-9)


@pytest.mark.parametrize("include_lookup", [False, True])
def test_every_number_agrees_with_a_second_route(monkeypatch, include_lookup):
    # Three loci to estimate from and two held out, of twelve variants each.
    monkeypatch.setattr(m5, "MIN_EB_LOCI", 3)
    chroms = ["chr8", "chr1", "chr2", "chr22", "chrX"]
    # In one of them the candidates leave mass out. It must not end the estimate.
    monkeypatch.setattr(m5, "_MAX_BOUND_OVER", 1.0)
    args = eb_case(chroms, n_variants=12, tight=[2])
    frozen = args["theta_frozen"].vector()
    cfg = PriorConfig(mode="eb", ridge_lambda=0.5, eb_include_lookup=include_lookup)
    out = estimate_eb(**args, cfg=cfg, seed=1)
    window, cand = _loci(args["window_local"]), _loci(args["cand"])
    est, unseen = (1, 2, 4), (0, 3)
    # Every locus has a choice between candidates.
    assert out.n_loci_est == 3 and np.diff(args["cand"].offsets).min() >= 2

    def local_objective(free):
        return sum(_log_marginal(*window[i], free) for i in est) - 0.25 * float(free @ free)

    assert set(out.fit.theta) == set(LOCAL)
    theta = np.array([out.fit.theta[name] for name in LOCAL])
    assert np.abs(theta).min() > 0.01
    assert out.fit.objective == pytest.approx(local_objective(theta), rel=1e-12)
    _assert_best(local_objective, theta, out.fit.objective, LOCAL)
    for name, weights in (("uniform", np.zeros(3)), ("fixed", frozen[:3]), ("eb", theta)):
        mean = np.mean([_log_marginal(*window[i], weights) for i in unseen])
        assert out.holdout[name] == pytest.approx(mean, rel=1e-12)
    d = [_log_marginal(*window[i], theta) - _log_marginal(*window[i], np.zeros(3)) for i in unseen]
    _assert_paired_t_test(out.holdout_test, d)

    used = frozen[3:]
    if include_lookup:
        lookup = out.lookup

        def lookup_objective(free):
            full = np.concatenate([theta, free])
            return sum(_log_marginal(*cand[i], full) for i in est) - 0.25 * float(free @ free)

        found = np.array([lookup.fit.theta[name] for name in LOOKUP])
        assert found[0] > 0.01 and {k: lookup.fit.theta[k] for k in LOCAL} == out.fit.theta
        assert lookup.fit.objective == pytest.approx(lookup_objective(found), rel=1e-12)
        _assert_best(lookup_objective, found, lookup.fit.objective, LOOKUP)
        for name, weights in (("none", np.zeros(2)), ("fixed", frozen[3:]), ("eb", found)):
            full = np.concatenate([theta, weights])
            mean = np.mean([_log_marginal(*cand[i], full) for i in unseen])
            assert lookup.holdout[name] == pytest.approx(mean, rel=1e-12)
        d = [
            _log_marginal(*cand[i], np.concatenate([theta, found]))
            - _log_marginal(*cand[i], np.concatenate([theta, np.zeros(2)]))
            for i in unseen
        ]
        _assert_paired_t_test(lookup.holdout_test, d)
        assert lookup.used == "eb"
        used = found
    else:
        assert out.lookup is None

    inside = args["pass1_candidate"].reshape(5, 12)
    bounds = [
        _bound(b, a, here, theta, used.sum()) for (b, a), here in zip(window, inside, strict=True)
    ]
    values = dict(zip(ANNOTATIONS, [*theta, *used], strict=True))
    weights = dataclasses.replace(args["theta_frozen"], values=values)
    assert m5._bounds(args["window_local"], args["pass1_candidate"], weights) == pytest.approx(bounds, rel=1e-9)  # pyright: ignore[reportPrivateUsage]
    assert out.frac_bound_over == np.mean(np.array(bounds) > 0.05) > 0


@pytest.mark.parametrize("include_lookup", [False, True])
def test_intervals_are_quantiles_of_200_refits_of_the_estimation_loci(eb_inputs, include_lookup):
    cfg = PriorConfig(mode="eb", ridge_lambda=4.0, eb_include_lookup=include_lookup)
    out = estimate_eb(**eb_inputs, cfg=cfg, seed=7)
    keep = [i for i, c in enumerate(CHROMS_60) if c not in ("chr8", "chr22")]
    window, cand = (_loci(eb_inputs[name]) for name in ("window_local", "cand"))

    def starts(names):
        return [dict.fromkeys(names, 0.0), {k: PRESPECIFIED[k] for k in names}]

    rng = np.random.default_rng(7)
    refits = []
    for _ in range(200):
        drawn = [keep[i] for i in rng.integers(0, len(keep), len(keep))]
        fit = fit_theta(_joined([window[i] for i in drawn], LOCAL), LOCAL, {}, starts(LOCAL), 4.0)
        if include_lookup:
            # The second step takes the local weights of the same replicate.
            batch = _joined([cand[i] for i in drawn], ANNOTATIONS)
            fit = fit_theta(batch, LOOKUP, fit.theta, starts(LOOKUP), 4.0)
        refits.append(fit.theta)
    names = ANNOTATIONS if include_lookup else LOCAL
    assert set(out.theta.intervals) == set(names)
    for name in names:
        low, high = np.quantile([refit[name] for refit in refits], [0.025, 0.975])
        assert out.theta.intervals[name] == pytest.approx((low, high), abs=1e-4)
        assert low - 1e-4 <= out.theta.values[name] <= high + 1e-4


# --- known weights -----------------------------------------------------------------

# Four times the largest standard deviation of a weight, 0.092, over 200 seeds of
# ``simulated_loci`` with 1,000 loci; the largest error over these seeds was 0.30.
_TOLERANCE = 0.37


@pytest.mark.parametrize("truth", [(1.10, 0.41, 2.30), (0.0, 0.0, 0.0)])
def test_the_estimate_recovers_known_weights(monkeypatch, truth):
    monkeypatch.setattr(m5, "_N_BOOT", 1)
    args = simulated_loci(truth, n_est=1000, n_held=250, seed=0)
    assert args["theta_frozen"].values == PRESPECIFIED
    fit = estimate_eb(**args, cfg=EB, seed=1).fit
    assert [fit.theta[name] for name in LOCAL] == pytest.approx(truth, abs=_TOLERANCE)

    # On the candidates, which the frozen weights chose, the same estimate is too low.
    cand = _joined(_loci(args["cand"])[:1000], ANNOTATIONS)
    starts = [dict.fromkeys(LOCAL, 0.0), {k: PRESPECIFIED[k] for k in LOCAL}]
    biased = fit_theta(cand, LOCAL, dict.fromkeys(LOOKUP, 0.0), starts, EB.ridge_lambda).theta
    assert biased["coding_splice"] < truth[2] - _TOLERANCE


def test_the_held_out_scores_are_those_of_the_window(monkeypatch):
    # The held-out loci have the same enrichment, so that the estimate is better than a
    # uniform prior. On their candidates the order is the other way round (100 of 100 seeds).
    monkeypatch.setattr(m5, "_N_BOOT", 1)
    args = simulated_loci((0.5, 0.2, 0.8), n_est=500, n_held=250, seed=0)
    out = estimate_eb(**args, cfg=EB, seed=1)
    assert out.used == "eb" and out.holdout["eb"] > out.holdout["uniform"]
    theta = np.array([*(out.fit.theta[name] for name in LOCAL), 0.0, 0.0])
    held_out = _loci(args["cand"])[500:]
    on_candidates = [np.mean([_log_marginal(b, a, t) for b, a in held_out]) for t in (theta, np.zeros(5))]
    assert on_candidates[0] < on_candidates[1]


def test_lookup_scores_do_not_enter_the_default_estimate(eb_inputs):
    cand = eb_inputs["cand"]
    other = cand.a.copy()
    other[:, 3:] = np.random.default_rng(5).random((len(other), 2))
    changed = {**eb_inputs, "cand": dataclasses.replace(cand, a=other)}
    assert estimate_eb(**changed, cfg=EB, seed=1) == estimate_eb(**eb_inputs, cfg=EB, seed=1)


# --- the second step, for the lookup weights ---------------------------------------


@pytest.mark.parametrize(
    ("n_est", "n_held", "significant", "used"),
    [
        ((24, 6), (6, 2), False, "eb"),
        # Worse than no lookup weight, but the larger frozen one is worse still.
        ((24, 6), (2, 6), True, "eb"),
        ((45, 5), (2, 6), True, "fixed"),
    ],
)
def test_the_second_step_by_hand(n_est, n_held, significant, used):
    args = two_variant_loci(n_est, n_held)
    out = estimate_eb(**args, cfg=EB_LOOKUP, seed=1)
    # The causal variant has the score in k of n loci. With weight t its prior is
    # s = 1 / (1 + exp(-t)) there and 1 - s elsewhere, so that the penalized likelihood
    # k log s + (n - k) log(1 - s) - t^2 / 2 is largest where k - n s = t.
    k, n = n_est[0], sum(n_est)
    t = float(brentq(lambda x: k - n / (1 + math.exp(-x)) - x, 0, 3))  # pyright: ignore[reportArgumentType]
    assert (t > PRESPECIFIED["ag_impact"]) == (n_est == (45, 5)) and 1.0 < t < BOUNDS["ag_impact"][1]
    assert out.lookup.fit.theta["ag_impact"] == pytest.approx(t, abs=1e-4)
    assert out.lookup.fit.theta["ag_x_ctx"] == pytest.approx(0, abs=1e-4)
    s, (first, second) = 1 / (1 + math.exp(-t)), n_held
    assert out.lookup.holdout == pytest.approx(
        {
            "none": 60 - math.log(2),
            "fixed": 60 + (first * math.log(4 / 5) + second * math.log(1 / 5)) / 8,
            "eb": 60 + (first * math.log(s) + second * math.log(1 - s)) / 8,
        },
        abs=1e-4,
    )
    # No local annotation tells the variants apart. The local estimate stays either way.
    assert out.used == "eb" and out.holdout == pytest.approx(dict.fromkeys(("uniform", "fixed", "eb"), 60 - math.log(2)))
    assert [out.theta.values[k] for k in LOCAL] == pytest.approx([0, 0, 0], abs=1e-4)
    assert out.lookup.holdout_test.significant == significant
    reason = None if used == "eb" else "holdout_worse_than_none"
    assert (out.lookup.used, out.lookup.reason) == (used, reason)
    expected = out.lookup.fit.theta if used == "eb" else PRESPECIFIED
    assert {k: out.theta.values[k] for k in LOOKUP} == {k: expected[k] for k in LOOKUP}
    assert out.theta.source == {"local": "eb", "lookup": "eb" if used == "eb" else "prespecified"}
    assert set(out.theta.intervals) == set(ANNOTATIONS if used == "eb" else LOCAL)
    warnings = outcome_warnings(out)
    assert EB_LOOKUP_NOTICE in warnings
    assert any("holdout_worse_than_none" in w for w in warnings) == (used == "fixed")
    assert any("not below the frozen" in w for w in warnings) == (significant and used == "eb")


def test_the_second_step_leaves_the_local_weights_alone(eb_inputs):
    one, two = (estimate_eb(**eb_inputs, cfg=cfg, seed=1) for cfg in (EB, EB_LOOKUP))
    assert one.lookup is None and two.lookup.used == "eb"
    assert (one.fit, one.holdout) == (two.fit, two.holdout)
    for name in LOCAL:
        assert one.theta.values[name] == two.theta.values[name] == two.lookup.fit.theta[name]
        assert one.theta.intervals[name] == two.theta.intervals[name]


def test_no_second_step_after_a_rejected_first_one(
    eb_inputs_adversarial_holdout, eb_inputs_29_loci, monkeypatch
):
    monkeypatch.delattr(m5, "_estimate_lookup")
    for args in (eb_inputs_adversarial_holdout, eb_inputs_29_loci):
        out = estimate_eb(**args, cfg=EB_LOOKUP, seed=1)
        assert (out.used, out.lookup) == ("fixed", None)
        assert EB_LOOKUP_NOTICE not in outcome_warnings(out)
        assert outcome_json(out, len(args["locus_chroms"]), EB_LOOKUP, 1)["lookup"] is None


def test_the_coverage_bound_rejects_both_steps(eb_inputs_tight_candidates):
    out = estimate_eb(**eb_inputs_tight_candidates, cfg=EB_LOOKUP, seed=1)
    assert (out.used, out.reason) == ("fixed", "coverage_bound")
    assert out.theta is eb_inputs_tight_candidates["theta_frozen"]
    assert (out.lookup.used, out.lookup.reason) == ("fixed", "coverage_bound")
    warnings = outcome_warnings(out)
    assert len(warnings) == 2 and "coverage_bound" in warnings[0] and warnings[1] == EB_LOOKUP_NOTICE


# --- the test on the held-out loci -------------------------------------------------


@pytest.mark.parametrize(
    ("n_held", "significant"), [((3, 0), False), ((2, 1), False), ((1, 2), False), ((0, 3), True)]
)
def test_three_held_out_loci_by_hand(n_held, significant):
    out = estimate_eb(**two_variant_loci((24, 6), n_held), cfg=EB_LOOKUP, seed=1)
    weight = out.lookup.fit.theta["ag_impact"]
    s = 1 / (1 + math.exp(-weight))
    d = [math.log(2 * s)] * n_held[0] + [math.log(2 * (1 - s))] * n_held[1]
    test, mean = out.lookup.holdout_test, sum(d) / 3
    assert (test.n_loci, test.df, test.mean_diff) == (3, 2, pytest.approx(mean, rel=1e-9))
    if 0 in n_held:
        # The same difference in every locus: the sign of the mean decides.
        assert (test.se, test.t, test.p) == (0.0, None, None)
    else:
        se = math.sqrt(sum((x - mean) ** 2 for x in d) / 2 / 3)
        t = mean / se
        p = 0.5 + t / (2 * math.sqrt(2 + t * t))  # Student's t with 2 degrees of freedom
        assert (test.se, test.t, test.p) == pytest.approx((se, t, p), rel=1e-9)
    # With one locus for it and two against it the mean is negative, but within noise.
    assert (mean < 0) == (n_held[1] >= 2)
    assert test.significant == significant


def _with_differences(monkeypatch, d, step, fixed=0.0):
    """Let the held-out scores differ from the baseline in ``step``.

    Those of the estimate by ``d``, and those of the frozen weights by ``fixed``.
    """
    d = np.array(d)
    flat = [np.full(d.size, 26.0)] * 3  # uniform or none, fixed, eb
    other = [flat[0], flat[0] + fixed, flat[0] + d]
    values = iter([*other, *flat] if step == 1 else [*flat, *other])
    monkeypatch.setattr(m5, "log_marginals", lambda *_: next(values))


@pytest.mark.parametrize("step", [1, 2])
@pytest.mark.parametrize(
    ("d", "fixed", "significant", "replaced"),
    [
        ([-1.0, -2.0, -3.0], -1.5, True, True),
        ([-1.0, -2.0, -3.0], -2.5, True, False),
        ([-1.0, -2.0, -3.0], -2.0, True, False),  # as good as the estimate
        ([0.0, -2.0, -4.0], -1.5, False, False),
        ([0.0, -2.0, -4.0], -2.5, False, False),
        # the same difference at every locus
        ([-2.0, -2.0, -2.0], -1.5, True, True),
        ([-2.0, -2.0, -2.0], -2.5, True, False),
    ],
)
def test_frozen_weights_replace_an_estimate_only_if_they_score_higher(
    eb_inputs, monkeypatch, step, d, fixed, significant, replaced
):
    _with_differences(monkeypatch, d, step, fixed)
    out = estimate_eb(**eb_inputs, cfg=EB_LOOKUP, seed=1)
    result = out if step == 1 else out.lookup
    assert result.holdout_test.significant == significant
    reason = "holdout_worse_than_uniform" if step == 1 else "holdout_worse_than_none"
    assert (result.used, result.reason) == (("fixed", reason) if replaced else ("eb", None))
    names = LOCAL if step == 1 else LOOKUP
    weights = PRESPECIFIED if replaced else result.fit.theta
    assert all(out.theta.values[name] == weights[name] for name in names)
    record = outcome_json(out, 60, EB_LOOKUP, 1)
    assert (record if step == 1 else record["lookup"])["holdout_test"]["significant"] == significant

    kept = [w for w in outcome_warnings(out) if "not below the frozen" in w]
    assert len(kept) == (significant and not replaced)
    if kept:
        assert ("uniform prior" if step == 1 else "lookup weights of 0") in kept[0]
        p = result.holdout_test.p
        assert ("same difference" if p is None else f"p = {p:.2g}") in kept[0]


@pytest.mark.parametrize("step", [1, 2])
@pytest.mark.parametrize(
    ("d", "p", "used"),
    [
        # se = 1 / sqrt(3), and p = 1/2 + t / (2 sqrt(2 + t^2)) with t = mean / se
        ([-0.65, -1.65, -2.65], 0.0518, "eb"),
        ([-0.72, -1.72, -2.72], 0.0484, "fixed"),
        ([1.0, 2.0, 3.0], 0.9629, "eb"),
        # se = 0
        ([-(2.0**-31)] * 3, None, "eb"),  # 4.7e-10
        ([-(2.0**-29)] * 3, None, "fixed"),  # 1.9e-9
        ([0.0] * 3, None, "eb"),
        # no test
        ([-5.0], None, "eb"),
    ],
)
def test_the_decision_on_the_held_out_loci(eb_inputs, monkeypatch, step, d, p, used):
    _with_differences(monkeypatch, d, step)
    out = estimate_eb(**eb_inputs, cfg=EB_LOOKUP, seed=1)
    result = out if step == 1 else out.lookup
    reason = "holdout_worse_than_uniform" if step == 1 else "holdout_worse_than_none"
    assert (result.used, result.reason) == (used, None if used == "eb" else reason)
    if len(d) < 2:
        assert result.holdout_test is None and result.holdout["eb"] == 21.0
    else:
        assert result.holdout_test.p == (None if p is None else pytest.approx(p, abs=1e-4))


def test_loci_without_a_choice_give_exactly_no_difference():
    # One candidate per held-out locus: any weights give the same score, and rounding must
    # not look like a small but consistent loss.
    args = simulated_loci((1.10, 0.41, 2.30), n_est=100, n_held=40, seed=0)
    cand, chosen = args["cand"], args["pass1_candidate"].copy()
    rows = np.concatenate([np.arange(cand.offsets[100]), cand.offsets[100:-1]])
    first = np.flatnonzero(chosen)[rows]
    chosen[:] = False
    chosen[first] = True
    sizes = np.concatenate([np.diff(cand.offsets)[:100], np.ones(40, dtype=np.int64)])
    a = cand.a[rows]
    a[-40:, 3] = np.random.default_rng(1).random(40)
    args["cand"] = LocusBatch(cand.log_bf[rows], a, np.cumsum([0, *sizes]), ANNOTATIONS)
    args["pass1_candidate"] = chosen
    lookup = estimate_eb(**args, cfg=EB_LOOKUP, seed=1).lookup
    assert lookup.holdout_test.mean_diff == lookup.holdout_test.se == 0.0
    assert lookup.reason != "holdout_worse_than_none"


@pytest.mark.parametrize("n_held", [0, 1])
def test_fewer_than_two_held_out_loci_are_a_warning(n_held):
    out = estimate_eb(**eb_case(["chr1"] * 30 + ["chr8"] * n_held), cfg=EB_LOOKUP, seed=1)
    assert (out.holdout is None) == (n_held == 0)
    assert out.used == out.lookup.used == "eb"
    assert out.holdout_test is out.lookup.holdout_test is None
    (warning,) = [w for w in outcome_warnings(out) if w != EB_LOOKUP_NOTICE]
    assert "fewer than two held-out loci" in warning
    t = outcome_json(out, 30 + n_held, EB_LOOKUP, 1)
    assert t["holdout_test"] is None and t["lookup"]["holdout_test"] is None


def test_the_record_has_the_test_and_only_finite_numbers():
    out = estimate_eb(**two_variant_loci((24, 6), (3, 5)), cfg=EB_LOOKUP, seed=1)
    t = outcome_json(out, 38, EB_LOOKUP, 1)
    keys = ["n_loci", "mean_diff", "se", "t", "df", "p", "alpha", "significant"]
    for block in (t["holdout_test"], t["lookup"]["holdout_test"]):
        assert list(block) == keys and (block["n_loci"], block["df"], block["alpha"]) == (8, 7, 0.05)
    # No local annotation tells the variants apart, so that the first step has se = 0.
    assert (t["holdout_test"]["se"], t["holdout_test"]["t"], t["holdout_test"]["p"]) == (0.0, None, None)
    assert t["lookup"]["holdout_test"]["p"] == out.lookup.holdout_test.p < 1
    json.dumps(t, allow_nan=False)


def test_the_record_says_what_the_numbers_are_computed_on(eb_inputs):
    out = estimate_eb(**eb_inputs, cfg=EB_LOOKUP, seed=3)
    t = outcome_json(out, 60, EB_LOOKUP, 3)
    assert set(t["fit"]["theta"]) == set(LOCAL) and set(t["lookup"]["fit"]["theta"]) == set(LOOKUP)
    for block, basis in ((t, "window"), (t["lookup"], "candidates only")):
        assert basis in block["fit_basis"] and basis in block["holdout_basis"]
        assert "choose between the estimate and the frozen weights" in block["holdout_use"]
    assert t["lookup"]["approximate"] is True and t["lookup"]["holdout"] == out.lookup.holdout
    assert (t["lookup"]["used"], t["lookup"]["reason"]) == ("eb", None)
    assert (t["n_loci_est"], t["n_loci_holdout"], t["n_boot"], t["seed"]) == (45, 15, 200, 3)


def test_a_fit_without_convergence_is_a_warning(eb_inputs):
    out = estimate_eb(**eb_inputs, cfg=EB_LOOKUP, seed=1)
    assert outcome_warnings(out) == [EB_LOOKUP_NOTICE]
    bad = dataclasses.replace(out.fit, converged=False)
    lookup = dataclasses.replace(out.lookup, fit=dataclasses.replace(out.lookup.fit, converged=False))
    for changed in (dataclasses.replace(out, fit=bad), dataclasses.replace(out, lookup=lookup)):
        assert any("did not report convergence" in w for w in outcome_warnings(changed))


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


def test_the_bound_uses_the_estimate_and_not_the_frozen_weights(eb_inputs, monkeypatch):
    seen = []
    real = m5._bounds  # pyright: ignore[reportPrivateUsage]
    monkeypatch.setattr(m5, "_bounds", lambda w, c, theta: seen.append(theta) or real(w, c, theta))
    out = estimate_eb(**eb_inputs, cfg=EB, seed=1)
    first = PRESPECIFIED | out.fit.theta
    assert [theta.values for theta in seen] == [first] and first != PRESPECIFIED
    # With a second step, its weights count if they are used.
    for args in (eb_inputs, two_variant_loci((45, 5), (2, 6))):
        seen.clear()
        out = estimate_eb(**args, cfg=EB_LOOKUP, seed=1)
        lookup = out.lookup.fit.theta if out.lookup.used == "eb" else PRESPECIFIED | out.fit.theta
        assert [theta.values for theta in seen] == [lookup] == [out.theta.values]


def test_every_fit_starts_at_zero_and_at_the_frozen_weights(eb_inputs, monkeypatch):
    seen = []

    def spy(batch, free, fixed, starts, *args, **kwargs):
        seen.append((batch.names, tuple(free), set(fixed), tuple(starts)))
        return fit_theta(batch, free, fixed, starts, *args, **kwargs)

    monkeypatch.setattr(m5, "fit_theta", spy)
    monkeypatch.setattr(m5, "_N_BOOT", 2)

    def call(names, free, fixed):
        starts = (dict.fromkeys(free, 0.0), {k: PRESPECIFIED[k] for k in free})
        return names, free, set(fixed), starts

    local, lookup = call(LOCAL, LOCAL, ()), call(ANNOTATIONS, LOOKUP, LOCAL)
    estimate_eb(**eb_inputs, cfg=EB, seed=1)
    assert seen == [local] * 3  # the estimate and two refits
    seen.clear()
    estimate_eb(**eb_inputs, cfg=EB_LOOKUP, seed=1)
    assert seen == [local, lookup] * 3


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
