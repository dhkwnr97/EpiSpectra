# The test bodies are kept verbatim from the task brief, which leaves parameters unannotated.
# pyright: reportMissingParameterType=false, reportUnknownParameterType=false
import math

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from epispectra.core.candidates import (
    coverage_for_budget,
    excluded_mass_bound,
    select_candidates,
)
from epispectra.core.posterior import log_posterior
from epispectra.core.theta import LOCAL, LOOKUP, prespecified_theta


def test_bound_at_defaults_is_0p8_percent():
    assert math.isclose(excluded_mass_bound(0.001, math.log(8)), 0.008 / 1.007, rel_tol=1e-12)
    assert excluded_mass_bound(0.0, math.log(20)) == 0.0 and excluded_mass_bound(1.0, 0.0) == 1.0


def test_coverage_is_reached_and_minimal():
    a = np.random.default_rng(1).dirichlet(np.full(5000, 0.05))
    m = select_candidates(a, 0.999, 5000)
    assert a[m].sum() >= 0.999 - 1e-12
    assert a[m].sum() - a[m].min() < 0.999
    assert select_candidates(a, 0.999, 10).sum() == 10


def test_budget_lowers_common_coverage():
    rng = np.random.default_rng(2)
    alphas = [rng.dirichlet(np.full(2000, 0.3)) for _ in range(50)]
    c = coverage_for_budget(alphas, 0.999, 1000, 5000)
    assert c < 0.999
    assert sum(int(select_candidates(a, c, 1000).sum()) for a in alphas) <= 5000


@given(st.integers(0, 10_000))
def test_candidate_posterior_is_within_bound(seed):   # spec test 8
    rng = np.random.default_rng(seed)
    n, th = 300, prespecified_theta()
    log_bf = rng.normal(0, 4, n)
    a_loc, a_look = rng.uniform(0, 1, (n, 3)), rng.uniform(0, 1, (n, 2))
    s_loc, s_look = a_loc @ th.vector(LOCAL), a_look @ th.vector(LOOKUP)
    alpha1 = np.exp(log_posterior(log_bf, s_loc)[0])
    c = select_candidates(alpha1, 0.99, 1000)
    b = excluded_mass_bound(1 - alpha1[c].sum(), th.lookup_sum())
    full = np.exp(log_posterior(log_bf, s_loc + s_look)[0])
    cand = np.exp(log_posterior(log_bf[c], (s_loc + s_look)[c])[0])
    assert full[~c].sum() <= b + 1e-12
    assert np.all(cand - full[c] <= b / (1 - b) + 1e-12) and np.all(cand >= full[c] - 1e-12)


def test_uniform_mass_outside():                      # spec test 14
    rng = np.random.default_rng(4)
    log_bf, s_loc = rng.normal(0, 4, 500), rng.uniform(0, 2, 500)
    alpha_u = np.exp(log_posterior(log_bf, np.zeros(500))[0])
    c = select_candidates(np.exp(log_posterior(log_bf, s_loc)[0]), 0.999, 1000)
    assert abs(alpha_u.sum() - 1.0) <= 1e-9
    assert 0.0 <= 1.0 - alpha_u[c].sum() <= 1.0


def test_budget_below_one_candidate_per_locus_raises():
    alphas = [np.array([0.5, 0.5])] * 3 + [np.array([])]
    with pytest.raises(ValueError, match=r"lookup budget is too small.*\b3\b.*\b2\b"):
        coverage_for_budget(alphas, 0.999, 1000, 2)


def test_budget_of_one_candidate_per_locus_is_met():
    alphas = [np.array([0.5, 0.5])] * 3 + [np.array([])]
    c = coverage_for_budget(alphas, 0.999, 1000, 3)
    assert sum(int(select_candidates(a, c, 1000).sum()) for a in alphas) <= 3
