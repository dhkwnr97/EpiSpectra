import math

import numpy as np
import pytest

from epispectra.core.abf import approx_variance, default_w, log_abf


def test_bf_at_z_zero():  # spec test 1
    v, w = 4e-4, 0.04
    bf = math.exp(log_abf(np.array([0.0]), np.array([v]), w)[0])
    assert math.isclose(bf, math.sqrt(v / (v + w)), rel_tol=1e-12)


def test_log_bf_difference_same_v():  # spec test 1
    v, w = 4e-4, 0.04
    lb = log_abf(np.array([5.0, 3.0]), np.array([v, v]), w)
    assert math.isclose(lb[0] - lb[1], (25.0 - 9.0) / 2 * w / (v + w), rel_tol=1e-12)


def test_finite_at_abs_z_40():  # spec test 9
    lb = log_abf(np.array([40.0, -40.0, 0.0]), np.full(3, 1e-4), 0.04)
    assert np.all(np.isfinite(lb)) and lb[0] == lb[1] and lb[0] > 700


def test_default_w():
    assert default_w("case_control") == 0.04 and default_w("quantitative") == 0.0225


def test_approx_variance():
    p = np.array([0.5, 0.1])
    assert np.allclose(approx_variance(1e5, p, "quantitative"), 1 / (2 * 1e5 * p * (1 - p)))
    assert np.allclose(approx_variance(1e5, p, "case_control", 0.25),
                       1 / (2 * 1e5 * 0.25 * 0.75 * p * (1 - p)))
    with pytest.raises(ValueError):
        approx_variance(1e5, p, "case_control", None)
