"""Project-wide pytest fixtures.

Keep this small: only fixtures used by ≥ 2 test modules belong here. Domain-
specific fixtures live next to their tests.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from epispectra.util.seeds import SEED, set_global_seed


@pytest.fixture(autouse=True)
def _seed_every_test() -> None:  # pyright: ignore[reportUnusedFunction]
    """Reset the global seed before every test for byte-level reproducibility."""
    set_global_seed(SEED)


@pytest.fixture
def tmp_data_root(tmp_path: Path) -> Path:
    """Disposable `epispectra_data/` root for tests that need on-disk paths."""
    root = tmp_path / "epispectra_data"
    (root / "raw").mkdir(parents=True)
    (root / "interim").mkdir()
    (root / "processed").mkdir()
    (root / "artifacts").mkdir()
    return root


def write_cfg(directory: Path, **sections: dict[str, Any]) -> Path:
    """Write a minimal valid run config as YAML and return its path.

    Each keyword argument is a config section whose keys are written over the base
    ones. All paths are inside ``directory``; none of the input files is created.
    """
    config: dict[str, dict[str, Any]] = {
        "input": {
            "sumstats": str(directory / "sumstats.tsv"),
            "build": "hg38",
            "trait_type": "quantitative",
        },
        "reference": {
            "genome": str(directory / "genome.fa"),
            "bundle": str(directory / "bundle"),
        },
        "context": {"groups": ["b_cell"]},
        "runtime": {"out_dir": str(directory / "runs"), "cache_dir": str(directory / "cache")},
    }
    for name, patch in sections.items():
        config[name] = {**config.get(name, {}), **patch}
    path = directory / "config.yaml"
    path.write_text(yaml.safe_dump(config, allow_unicode=True), encoding="utf-8")
    return path
