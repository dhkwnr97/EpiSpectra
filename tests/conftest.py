"""Project-wide pytest fixtures.

Keep this small: only fixtures used by ≥ 2 test modules belong here. Domain-
specific fixtures live next to their tests.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import polars as pl
import pytest
import yaml

from epispectra.config import InputConfig
from epispectra.m0.harmonize import GWAS_SSF
from epispectra.m0.refseq import RefGenome
from epispectra.util.seeds import SEED, set_global_seed
from tests.fixtures.genome import make_genome
from tests.fixtures.mini_bundle import MiniBundle, make_mini_bundle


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


@pytest.fixture(scope="session")
def genome(tmp_path_factory: pytest.TempPathFactory) -> RefGenome:
    """The synthetic reference genome, written once per session."""
    return RefGenome(make_genome(tmp_path_factory.mktemp("genome")))


@pytest.fixture
def mini(tmp_path: Path, genome: RefGenome) -> MiniBundle:
    """A synthetic annotation bundle of the test's own, which it may change."""
    return make_mini_bundle(tmp_path, genome)


@pytest.fixture
def ssf_cfg(tmp_path: Path) -> InputConfig:
    """An hg38 quantitative-trait input with GWAS-SSF column names."""
    return InputConfig(
        sumstats=tmp_path / "sumstats.tsv",
        build="hg38",
        trait_type="quantitative",
        n_total=100_000,
        columns=GWAS_SSF,
    )


def frame(
    rows: Sequence[Mapping[str, object]] | None = None, **columns: Sequence[object]
) -> pl.DataFrame:
    """A polars frame from a list of row dicts or from one list per column.

    A key that a row lacks is null in that row.
    """
    if rows is not None:
        names = dict.fromkeys(name for row in rows for name in row)
        columns = {name: [row.get(name) for row in rows] for name in names}
    return pl.DataFrame(columns, strict=False)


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
