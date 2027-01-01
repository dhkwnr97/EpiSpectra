"""Project-wide pytest fixtures.

Keep this small: only fixtures used by ≥ 2 test modules belong here. Domain-
specific fixtures live next to their tests.
"""

from __future__ import annotations

from pathlib import Path

import pytest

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
