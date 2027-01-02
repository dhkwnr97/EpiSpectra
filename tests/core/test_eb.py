# The test bodies are kept verbatim from the task brief, which leaves parameters unannotated.
# pyright: reportMissingParameterType=false, reportUnknownParameterType=false
import math

import numpy as np
import pytest
from scipy.special import logsumexp

from epispectra.core.eb import (
    LocusBatch,
    bootstrap_theta,
    fit_theta,
    log_marginals,
    loglik_and_grad,
    mean_log_marginal,
    start_offsets,
)
from epispectra.core.theta import BOUNDS, LOCAL, LOOKUP, PRESPECIFIED
from tests.fixtures.simulate import simulate_batch


def test_gradient_matches_finite_difference():        # spec test 6
    b = simulate_batch(40, 30, {"ctx_active": 0.7, "e2g_linked": -0.3, "coding_splice": 1.1}, seed=3)
    th, h = np.array([0.4, -0.2, 0.9]), 1e-5
    _, g = loglik_and_grad(th, b)
    num = np.array([(loglik_and_grad(th + h * e, b)[0] - loglik_and_grad(th - h * e, b)[0]) / (2 * h)
                    for e in np.eye(3)])
    assert np.allclose(g, num, rtol=1e-6, atol=1e-8)


@pytest.mark.slow
@pytest.mark.parametrize("true", [0.0, 1.0])
def test_recovers_theta(true):                        # spec test 7
    b = simulate_batch(2000, 50, {"ctx_active": true}, seed=11)
    start = [{"ctx_active": 0.0}]
    fit = fit_theta(b, ["ctx_active"], {}, start, ridge_lambda=0.0)
    boot = bootstrap_theta(b, ["ctx_active"], {}, start, ridge_lambda=0.0, n_boot=200, seed=20270101)
    se = boot[:, 0].std(ddof=1)
    assert fit.converged and se < 0.1
    assert abs(fit.theta["ctx_active"] - true) <= 4 * se


def test_fixed_weights_are_untouched():               # spec test 13
    b = simulate_batch(100, 40, dict(PRESPECIFIED), seed=5)
    fixed = {k: PRESPECIFIED[k] for k in LOOKUP}
    starts = [{k: 0.0 for k in LOCAL}, {k: PRESPECIFIED[k] for k in LOCAL}]
    fit = fit_theta(b, list(LOCAL), fixed, starts)
    assert all(fit.theta[k] == PRESPECIFIED[k] for k in LOOKUP)
    assert all(BOUNDS[k][0] <= fit.theta[k] <= BOUNDS[k][1] for k in LOCAL)


def test_bootstrap_is_seeded_and_grouped():
    b = simulate_batch(60, 20, {"ctx_active": 0.5}, seed=7)
    g = np.repeat(np.arange(6), 10)
    args = (b, ["ctx_active"], {}, [{"ctx_active": 0.0}])
    x = bootstrap_theta(*args, n_boot=20, seed=1, groups=g)
    assert x.shape == (20, 1) and np.array_equal(x, bootstrap_theta(*args, n_boot=20, seed=1, groups=g))


def test_marginal_at_zero_theta():
    b = simulate_batch(10, 25, {"ctx_active": 0.0}, seed=9)
    expect = np.mean([logsumexp(b.log_bf[i:j]) - math.log(j - i) for i, j in zip(b.offsets[:-1], b.offsets[1:])])  # noqa: B905  # pyright: ignore[reportOperatorIssue]
    assert math.isclose(mean_log_marginal(np.zeros(1), b), expect, rel_tol=1e-12)


def test_log_marginals_per_locus():
    rng = np.random.default_rng(0)
    sizes = [1, 4, 30, 3]
    a = rng.random((sum(sizes), 2))
    a[35:] = a[35]  # the variants of the last locus have the same annotations
    b = LocusBatch(rng.normal(300, 200, len(a)), a, np.cumsum([0, *sizes]), ("ctx_active", "e2g_linked"))
    theta = np.array([2.0, -1.5])
    found = log_marginals(theta, b)
    assert found.shape == (4,) and found.mean() == pytest.approx(mean_log_marginal(theta, b), rel=1e-12)
    for i in range(4):
        one = LocusBatch(b.log_bf[b.offsets[i] : b.offsets[i + 1]], a[b.offsets[i] : b.offsets[i + 1]], np.array([0, sizes[i]]), b.names)
        assert found[i] == pytest.approx(loglik_and_grad(theta, one)[0], rel=1e-12)
    # Weights that cannot tell the variants of a locus apart change nothing, to the last bit.
    uniform = log_marginals(np.zeros(2), b)
    assert found[0] == uniform[0] == b.log_bf[0] and found[3] == uniform[3]


def test_start_offsets():
    assert start_offsets(np.array([2, 1, 3])).tolist() == [0, 2, 3, 6]
    counts = start_offsets(np.array([True, False, True]))
    assert counts.tolist() == [0, 1, 1, 2] and counts.dtype == np.int64
    assert start_offsets(np.zeros(0, dtype=np.int64)).tolist() == [0]


def test_the_grouped_bootstrap_draws_groups_and_not_loci():
    """Six groups of 20 equal loci: within a group a second draw changes nothing."""
    parts = [simulate_batch(1, 20, {"ctx_active": 0.5}, seed=seed) for seed in range(6)]
    b = LocusBatch(
        np.concatenate([np.tile(p.log_bf, 20) for p in parts]),
        np.concatenate([np.tile(p.a, (20, 1)) for p in parts]),
        np.arange(121, dtype=np.int64) * 20,
        parts[0].names,
    )
    args = (b, ["ctx_active"], {}, [{"ctx_active": 0.0}])
    by_locus = bootstrap_theta(*args, n_boot=40, seed=1)
    by_group = bootstrap_theta(*args, n_boot=40, seed=1, groups=np.repeat(np.arange(6), 20))
    # 6 independent units instead of 120, so about sqrt(20) times the spread.
    assert by_group.std() > 2 * by_locus.std()


def test_the_ridge_penalty_enters_the_fit():
    b = simulate_batch(60, 20, {"ctx_active": 1.0}, seed=7)
    args = (b, ["ctx_active"], {}, [{"ctx_active": 0.0}])
    free, ridged = (fit_theta(*args, ridge_lambda=r).theta["ctx_active"] for r in (0.0, 1.0))
    assert 0 < ridged < free - 1e-3
    # At the optimum the slope of the log likelihood equals that of the penalty.
    _, slope = loglik_and_grad(np.array([ridged]), b)
    assert slope[0] == pytest.approx(1.0 * ridged, abs=1e-3)
