# The test bodies are kept verbatim from the task brief, which leaves parameters unannotated.
# pyright: reportMissingParameterType=false, reportUnknownParameterType=false
import math

import numpy as np
from hypothesis import given
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from epispectra.core.posterior import (
    credible_set,
    log_posterior,
    make_ledger,
    prior_score,
)

locus = st.integers(1, 200).flatmap(lambda n: st.tuples(
    arrays(np.float64, n, elements=st.floats(-50, 800)),
    arrays(np.float64, (n, 5), elements=st.floats(0, 1)),
    arrays(np.float64, 5, elements=st.floats(-3.9, 3.9))))


@given(locus)
def test_ledger_identity_and_sum(x):                  # spec test 3
    log_bf, a, theta = x
    led = make_ledger(log_bf, a, theta)
    assert led.residual().max() <= 1e-9
    assert abs(np.exp(led.log_alpha).sum() - 1.0) <= 1e-9


@given(locus)
def test_theta_zero_is_uniform(x):                    # spec test 2
    log_bf, a, _ = x
    la, _ = log_posterior(log_bf, prior_score(a, np.zeros(5)))
    la0, _ = log_posterior(log_bf, np.zeros(len(log_bf)))
    assert np.array_equal(la, la0)


@given(locus)
def test_pairwise_identity(x):                        # spec test 4
    log_bf, a, theta = x
    la = make_ledger(log_bf, a, theta).log_alpha
    j, k = 0, len(la) - 1
    rhs = (log_bf[j] - log_bf[k]) + theta @ (a[j] - a[k])
    assert abs((la[j] - la[k]) - rhs) <= 1e-9


@given(locus, st.floats(0, 1), st.floats(-3.9, 3.9))
def test_constant_annotation_is_irrelevant(x, c, t):  # spec test 5
    log_bf, a, theta = x
    a2 = a.copy(); a2[:, 0] = c  # noqa: E702
    th2 = theta.copy(); th2[0] = t  # noqa: E702
    p1 = np.exp(make_ledger(log_bf, a2, theta).log_alpha)
    p2 = np.exp(make_ledger(log_bf, a2, th2).log_alpha)
    assert np.abs(p1 - p2).max() <= 1e-9


def test_single_variant_locus():
    la, lz = log_posterior(np.array([3.0]), np.array([0.7]))
    assert la[0] == 0.0 and math.isclose(lz, 3.7)


def test_credible_set_is_smallest_and_ties_are_stable():
    assert credible_set(np.array([0.5, 0.25, 0.25, 0.0]), 0.75).tolist() == [True, True, False, False]
    assert credible_set(np.array([0.95, 0.05])).tolist() == [True, False]
    assert credible_set(np.array([0.94, 0.06])).tolist() == [True, True]


def test_shift_from_uniform():
    rng = np.random.default_rng(0)
    log_bf, s = rng.normal(0, 5, 50), rng.normal(0, 1, 50)
    la, _ = log_posterior(log_bf, s)
    la0, _ = log_posterior(log_bf, np.zeros(50))
    assert np.allclose(la - la0, s - np.log(np.sum(np.exp(la0) * np.exp(s))), atol=1e-9)


def test_identical_rows_have_the_same_score_to_the_last_bit():
    rng = np.random.default_rng(3)
    for n in (1, 2, 3, 5, 8, 17, 100):
        row, theta = rng.random(5), rng.normal(size=5)
        a = np.vstack([rng.random((n, 5)), np.tile(row, (n, 1))])
        score = prior_score(a, theta)
        assert np.unique(score[n:]).size == 1
        # The ledger uses the same expression.
        assert np.array_equal(score, (a * theta).sum(axis=1))
