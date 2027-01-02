import json
import math
from typing import Literal

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from epispectra.bundle.manifest import BundleError
from epispectra.bundle.reader import Bundle
from epispectra.m2.transform import AgTransform, load_ag_transform
from tests.fixtures.mini_bundle import MiniBundle

GOOD: dict[str, object] = {
    "schema": 1,
    "version": "t1",
    "source": "context_max",
    "input_scale": "phred",
    "cut": 0.8,
}


def test_impact_values():
    t = AgTransform("1", "avi", "quantile")
    assert t.impact(np.array([0.5, 0.89, 0.9, 0.95, 1.0, -0.95])).tolist() == pytest.approx(
        [0, 0, 0, 0.5, 1.0, 0.5]
    )
    p = AgTransform("1", "avi", "phred")
    assert p.impact(np.array([10.0, 20.0, 10 * math.log10(20)])).tolist() == pytest.approx(
        [0.0, 0.9, 0.5]
    )
    assert np.isnan(t.impact(np.array([np.nan]))[0])


@given(st.lists(st.floats(0, 1), min_size=2, max_size=50))
def test_impact_is_monotone(xs: list[float]):
    y = AgTransform("1", "avi", "quantile").impact(np.sort(np.array(xs)))
    assert np.all(np.diff(y) >= 0) and y.min() >= 0 and y.max() <= 1


def test_to_quantile_and_the_input_stays_unchanged():
    x = np.array([-1.5, -0.25, 0.0, 2.0, np.nan])
    kept = x.copy()
    q = AgTransform("1", "avi", "quantile").to_quantile(x)
    assert q[:4].tolist() == [1.0, 0.25, 0.0, 1.0] and np.isnan(q[4])
    p = AgTransform("1", "avi", "phred").to_quantile(np.array([0.0, 30.0, np.nan]))
    assert p[:2].tolist() == pytest.approx([0.0, 0.999]) and np.isnan(p[2])
    AgTransform("1", "avi", "quantile").impact(x)
    assert np.array_equal(x, kept, equal_nan=True)


@pytest.mark.parametrize("scale", ["quantile", "phred"])
def test_float32_scores_give_impacts_within_bounds(scale: Literal["quantile", "phred"]):
    # The cache hands out float32; 1 - 0.9 in float32 arithmetic would pass 1.
    values = [0.0, 0.9, 0.95, 0.99, 1.0] if scale == "quantile" else [0.0, 10.0, 20.0, 40.0, 200.0]
    x = np.array(values, dtype=np.float32)
    t = AgTransform("1", "context_max", scale)
    y = t.impact(x)  # pyright: ignore[reportArgumentType]
    assert t.to_quantile(x).dtype == np.float64 and y.dtype == np.float64  # pyright: ignore[reportArgumentType]
    assert y.min() >= 0.0 and y.max() == 1.0
    assert y.tolist() == t.impact(x.astype(np.float64)).tolist()
    if scale == "quantile":
        assert y.tolist() == pytest.approx([0.0, 0.0, 0.5, 0.9, 1.0], abs=1e-6)


def test_load_from_the_mini_bundle(mini: MiniBundle):
    assert load_ag_transform(Bundle(mini.root)) == AgTransform("mini", "avi", "quantile", 0.9)


def write(mini: MiniBundle, data: dict[str, object]) -> Bundle:
    (mini.root / "ag_transform.json").write_text(json.dumps(data), encoding="utf-8")
    return Bundle(mini.root)


def test_load_takes_every_value_from_the_file(mini: MiniBundle):
    assert load_ag_transform(write(mini, GOOD)) == AgTransform("t1", "context_max", "phred", 0.8)


@pytest.mark.parametrize("key", list(GOOD))
def test_load_requires_every_key(mini: MiniBundle, key: str):
    bundle = write(mini, {k: v for k, v in GOOD.items() if k != key})
    with pytest.raises(BundleError, match=rf"ag_transform\.json.*{key}"):
        load_ag_transform(bundle)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("schema", 2),
        ("schema", True),
        ("version", ""),
        ("version", 1),
        ("source", "AVI"),
        ("input_scale", "raw"),
        ("cut", 1.0),
        ("cut", -0.1),
        ("cut", "0.9"),
        ("cut", True),
        ("cut", float("nan")),
    ],
)
def test_load_refuses_a_bad_value(mini: MiniBundle, key: str, value: object):
    bundle = write(mini, GOOD | {key: value})
    with pytest.raises(BundleError, match=rf"ag_transform\.json.*{key}"):
        load_ag_transform(bundle)


def test_load_reports_an_absent_file(mini: MiniBundle):
    (mini.root / "ag_transform.json").unlink()
    with pytest.raises(BundleError, match=r"ag_transform\.json"):
        load_ag_transform(Bundle(mini.root))
