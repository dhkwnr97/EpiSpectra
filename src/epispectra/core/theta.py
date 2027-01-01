"""Annotation names, pre-specified prior weights, their bounds and ``theta_frozen.json``."""

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

ANNOTATIONS: tuple[str, ...] = (
    "ctx_active",
    "e2g_linked",
    "coding_splice",
    "ag_impact",
    "ag_x_ctx",
)
LOCAL: tuple[str, ...] = ANNOTATIONS[:3]
LOOKUP: tuple[str, ...] = ANNOTATIONS[3:]
PRESPECIFIED: dict[str, float] = {
    "ctx_active": math.log(3),
    "e2g_linked": math.log(1.5),
    "coding_splice": math.log(10),
    "ag_impact": math.log(4),
    "ag_x_ctx": math.log(2),
}
BOUNDS: dict[str, tuple[float, float]] = {
    **{name: (-math.log(50), math.log(50)) for name in LOCAL},
    "ag_impact": (0.0, math.log(10)),
    "ag_x_ctx": (0.0, math.log(2)),
}

_SCHEMA = 1


@dataclass(frozen=True)
class Theta:
    """Prior weights of the annotations, on the log prior odds scale."""

    values: dict[str, float]
    # {"local": "prespecified" | "panel" | "eb" | "uniform",
    #  "lookup": "prespecified" | "eb" | "uniform"}
    source: dict[str, str]
    version: str
    intervals: dict[str, tuple[float, float]] | None = None

    def vector(self, names: Sequence[str] = ANNOTATIONS) -> NDArray[np.float64]:
        """Weights in the order of ``names``."""
        return np.array([self.values[name] for name in names], dtype=np.float64)

    def lookup_sum(self) -> float:
        """R, the sum of the lookup weights."""
        return sum(self.values[name] for name in LOOKUP)

    def scaled(self, factor: float) -> "Theta":
        """Multiply every weight by ``factor`` and clip to ``BOUNDS``; intervals are dropped."""
        values = {
            name: min(max(value * factor, BOUNDS[name][0]), BOUNDS[name][1])
            for name, value in self.values.items()
        }
        return Theta(values=values, source=dict(self.source), version=self.version)

    def max_noncoding_prior_odds(self) -> float:
        """Largest prior odds a non-coding variant can receive over an unannotated one.

        The score is affine in each of ``ctx_active``, ``e2g_linked`` and ``ag_impact``
        in [0, 1] (``ag_x_ctx`` is their product), so its maximum is at a vertex.
        """
        link, ctx, impact, both = (
            self.values[name] for name in ("e2g_linked", "ctx_active", "ag_impact", "ag_x_ctx")
        )
        return math.exp(max(0.0, link) + max(0.0, ctx, impact, ctx + impact + both))


def prespecified_theta() -> Theta:
    """The pre-specified weights."""
    return Theta(
        values=dict(PRESPECIFIED),
        source={"local": "prespecified", "lookup": "prespecified"},
        version="prespecified",
    )


def uniform_theta() -> Theta:
    """All weights zero, which gives the uniform prior."""
    return Theta(
        values=dict.fromkeys(ANNOTATIONS, 0.0),
        source={"local": "uniform", "lookup": "uniform"},
        version="uniform",
    )


def load_theta_frozen(path: Path) -> Theta:
    """Read ``theta_frozen.json``.

    Raises ``ValueError`` for an unsupported schema, an unknown or missing annotation
    name, a non-finite value or a value outside ``BOUNDS``.
    """
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema") != _SCHEMA:
        raise ValueError(f"unsupported schema: {data.get('schema')!r}, expected {_SCHEMA}")
    raw: dict[str, float] = data["theta"]
    unknown = sorted(set(raw) - set(ANNOTATIONS))
    if unknown:
        raise ValueError(f"unknown annotation names: {', '.join(unknown)}")
    missing = [name for name in ANNOTATIONS if name not in raw]
    if missing:
        raise ValueError(f"missing annotation names: {', '.join(missing)}")
    values = {name: float(raw[name]) for name in ANNOTATIONS}
    for name, value in values.items():
        low, high = BOUNDS[name]
        if not math.isfinite(value):
            raise ValueError(f"{name} is not finite: {value}")
        if not low <= value <= high:
            raise ValueError(f"{name} = {value} is outside the bounds [{low}, {high}]")
    intervals: dict[str, list[float]] | None = data["intervals"]
    return Theta(
        values=values,
        source=data["source"],
        version=data["version"],
        intervals=None
        if intervals is None
        else {name: (low, high) for name, (low, high) in intervals.items()},
    )


def save_theta_frozen(theta: Theta, path: Path, estimation: dict[str, Any] | None) -> None:
    """Write ``theta_frozen.json`` with sorted keys, so that the file hash is stable."""
    data = {
        "schema": _SCHEMA,
        "version": theta.version,
        "source": theta.source,
        "theta": theta.values,
        "intervals": theta.intervals,
        "estimation": estimation,
        "max_noncoding_prior_odds": theta.max_noncoding_prior_odds(),
    }
    path.write_text(
        json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
