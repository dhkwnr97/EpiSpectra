r"""Project logger + append-only run-log writer for `manifests/run_log.md`.

Every result-producing run appends one YAML block to `manifests/run_log.md` so
that the manuscript can trace every number back to a seed, FLAML config, and
P1-P5 sanity record.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from epispectra.util.paths import MANIFESTS_ROOT


def get_logger(name: str) -> logging.Logger:
    r"""Return a project-style logger.

    The handler is attached only once per process; subsequent calls return the
    cached logger. Format includes UTC timestamp and module path.
    """
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    handler = logging.StreamHandler()
    handler.setFormatter(
        logging.Formatter(
            fmt="%(asctime)sZ | %(levelname)-7s | %(name)s | %(message)s",
            datefmt="%Y-%m-%dT%H:%M:%S",
        )
    )
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    return logger


def _to_yaml_safe(obj: Any) -> Any:  # noqa: PLR0911
    """Convert numpy / pathlib / container objects into yaml.safe_dump-safe types."""
    # Handle NumPy objects before Python scalar isinstance checks.
    # In some NumPy/Python combinations, isinstance(np.float64(...), float) is True.
    if isinstance(obj, np.generic):
        return _to_yaml_safe(obj.item())

    if isinstance(obj, np.ndarray):
        return _to_yaml_safe(obj.tolist())

    if obj is None or type(obj) in {str, int, float, bool}:
        return obj

    if isinstance(obj, Path):
        return str(obj)

    if isinstance(obj, Mapping):
        return {
            str(_to_yaml_safe(k)): _to_yaml_safe(v)
            for k, v in obj.items()
        }

    if isinstance(obj, (list, tuple, set, frozenset)):
        return [_to_yaml_safe(v) for v in obj]

    return str(obj)


def append_run_log(
    record: dict[str, Any],
    path: Path = MANIFESTS_ROOT / "run_log.md",
) -> None:
    r"""Append one YAML-block row to `manifests/run_log.md`.

    The block is prefixed with a `-` so the resulting file remains valid YAML
    list syntax when parsed by `yaml.safe_load_all`.

    `timestamp` is auto-populated (UTC, ISO 8601) if absent from `record`.
    """
    record = dict(record)  # shallow copy; do not mutate caller's dict
    record.setdefault(
        "timestamp",
        datetime.now(tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
    )

    path.parent.mkdir(parents=True, exist_ok=True)
    
    safe_record = _to_yaml_safe(record)
    block = yaml.safe_dump([safe_record], sort_keys=False, default_flow_style=False)

    with path.open("a", encoding="utf-8") as fh:
        fh.write(block)
