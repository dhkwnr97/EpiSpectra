# The test bodies are kept verbatim from the task brief, which leaves parameters unannotated.
# pyright: reportMissingParameterType=false, reportUnknownParameterType=false
import itertools
import json
import math

import numpy as np
import pytest

from epispectra.core.theta import (
    ANNOTATIONS,
    BOUNDS,
    LOCAL,
    LOOKUP,
    PRESPECIFIED,
    Theta,
    load_theta_frozen,
    prespecified_theta,
    save_theta_frozen,
    uniform_theta,
)


def test_prespecified_and_groups():
    assert PRESPECIFIED == {"ctx_active": math.log(3), "e2g_linked": math.log(1.5),  # noqa: SIM300
                            "coding_splice": math.log(10), "ag_impact": math.log(4), "ag_x_ctx": math.log(2)}
    assert LOCAL == ("ctx_active", "e2g_linked", "coding_splice") and LOOKUP == ("ag_impact", "ag_x_ctx")


def test_bounds():
    assert BOUNDS["ag_impact"] == (0.0, math.log(10)) and BOUNDS["ag_x_ctx"] == (0.0, math.log(2))
    assert all(BOUNDS[k] == (-math.log(50), math.log(50)) for k in LOCAL)


def test_default_r_and_odds():
    t = prespecified_theta()
    assert math.isclose(t.lookup_sum(), math.log(8))
    assert math.isclose(t.max_noncoding_prior_odds(), 36.0)


def _theta(**changes: float) -> Theta:
    return Theta(values=PRESPECIFIED | changes, source={}, version="test")


def test_negative_link_weight_does_not_lower_the_largest_odds():
    assert math.isclose(_theta(e2g_linked=-1.0).max_noncoding_prior_odds(), 24.0)
    assert _theta(e2g_linked=-1.0).max_noncoding_prior_odds() == _theta(
        e2g_linked=0.0
    ).max_noncoding_prior_odds()


def test_largest_odds_leaves_out_a_strongly_negative_context_weight():
    # ctx_active + ag_x_ctx < 0: the best variant is outside active elements.
    theta = _theta(ctx_active=-2.0, e2g_linked=0.3)
    assert math.isclose(theta.max_noncoding_prior_odds(), math.exp(0.3 + math.log(4)))


def test_largest_odds_against_brute_force():
    rng = np.random.default_rng(0)

    def odds(theta: Theta, c, e, g):
        v = theta.values
        return np.exp(
            v["ctx_active"] * c + v["e2g_linked"] * e + v["ag_impact"] * g + v["ag_x_ctx"] * g * c
        )

    vertices = np.array(list(itertools.product((0.0, 1.0), repeat=3))).T
    for _ in range(300):
        theta = _theta(**{name: float(rng.uniform(*BOUNDS[name])) for name in ANNOTATIONS})
        largest = theta.max_noncoding_prior_odds()
        assert math.isclose(largest, odds(theta, *vertices).max())
        assert odds(theta, *rng.random((3, 200))).max() <= largest * (1 + 1e-12)


def test_scaled_clips():
    t2 = prespecified_theta().scaled(2.0)
    assert math.isclose(t2.values["ag_impact"], math.log(10))
    assert math.isclose(t2.values["ag_x_ctx"], math.log(2))
    assert math.isclose(t2.values["ctx_active"], 2 * math.log(3))
    assert math.isclose(prespecified_theta().scaled(0.5).values["coding_splice"], 0.5 * math.log(10))


def test_frozen_roundtrip_and_validation(tmp_path):
    p = tmp_path / "theta_frozen.json"
    save_theta_frozen(prespecified_theta(), p, estimation=None)
    assert load_theta_frozen(p).values == PRESPECIFIED
    bad = json.loads(p.read_text()); bad["theta"]["ag_impact"] = 3.0  # noqa: E702
    p.write_text(json.dumps(bad))
    with pytest.raises(ValueError, match="ag_impact"):
        load_theta_frozen(p)


def test_uniform_is_zero_with_uniform_source():
    t = uniform_theta()
    assert t.values == dict.fromkeys(ANNOTATIONS, 0.0) and t.version == "uniform"
    assert t.source == {"local": "uniform", "lookup": "uniform"}


def test_scaled_keeps_version_and_source_and_drops_intervals():
    t = Theta(values=dict(PRESPECIFIED), source={"local": "panel", "lookup": "prespecified"},
              version="v", intervals={"ctx_active": (0.5, 1.5)})
    t2 = t.scaled(0.5)
    assert t2.version == "v" and t2.source == t.source and t2.intervals is None


@pytest.mark.parametrize(
    ("section", "key", "value", "match"),
    [
        ("theta", "e2g_linked", None, "e2g_linked"),          # None: remove the key
        ("theta", "typo_name", 0.0, "typo_name"),
        ("theta", "ctx_active", math.nan, "ctx_active"),
        (None, "schema", 2, "schema"),
    ],
)
def test_frozen_rejects_malformed_files(tmp_path, section, key, value, match):
    p = tmp_path / "theta_frozen.json"
    save_theta_frozen(prespecified_theta(), p, estimation=None)
    data = json.loads(p.read_text())
    target = data if section is None else data[section]
    if value is None:
        del target[key]
    else:
        target[key] = value
    p.write_text(json.dumps(data))
    with pytest.raises(ValueError, match=match):
        load_theta_frozen(p)
