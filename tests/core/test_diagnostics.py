# The test bodies from the task brief are kept verbatim.
"""Tests of the per-locus diagnostics."""

import numpy as np

from epispectra.core.diagnostics import (
    close_competitor,
    prior_dominated,
    top_stable_under_theta,
    top_stable_under_w,
)
from epispectra.core.theta import prespecified_theta


def test_prior_dominated_thresholds():
    a, u = np.array([0.5, 0.5, 0.49, 0.9]), np.array([0.049, 0.05, 0.01, 0.04])
    assert prior_dominated(a, u).tolist() == [True, False, False, True]


def test_close_competitor():
    assert close_competitor(np.array([0.5, 0.3, 0.1, 0.1])).tolist() == [True, False, True, False]


def test_theta_sensitivity_detects_a_flip():
    log_bf, a = np.array([2.0, 0.5]), np.array([[0, 0, 0, 0, 0], [1.0, 0, 0, 0, 0]])     # s = (0, log 3): 1위는 0번
    assert top_stable_under_theta(log_bf, a, prespecified_theta()) is False            # 두 배면 2 log 3 = 2.2 > 1.5
    assert top_stable_under_theta(np.array([5.0, 0.5]), a, prespecified_theta()) is True


def test_w_sensitivity_detects_a_flip():
    z, v, s = np.array([6.0, 6.4]), np.array([1e-4, 4e-3]), np.zeros(2)
    assert top_stable_under_w(z, v, s, 0.04) is False
    # The flip is on the side of the smaller W only, and a prior can outweigh it.
    assert top_stable_under_w(z, v, s, 0.04, factors=(4.0,)) is True
    assert top_stable_under_w(z, v, np.array([0.0, 5.0]), 0.04) is True


def test_close_competitor_does_not_need_sorted_input():
    assert close_competitor(np.array([0.1, 0.3, 0.1, 0.5])).tolist() == [True, False, False, True]


def test_a_single_variant():
    one = np.array([1.0])
    assert close_competitor(one).tolist() == [False]
    assert top_stable_under_w(np.array([6.0]), np.array([4e-4]), np.zeros(1), 0.04) is True
    assert top_stable_under_theta(one, np.ones((1, 5)), prespecified_theta()) is True
