r"""Per `docs/v2_07 §2`: SEED = 42 must produce byte-identical RNG output across
two consecutive `set_global_seed` calls within the same process.

Covers `random`, `numpy`, and (when available) `torch`. FLAML's parallel
search has residual non-determinism by design (`docs/v2_07 §2`) — not tested here.
"""

from __future__ import annotations

import random

import numpy as np
import pytest

from epispectra.util.seeds import SEED, set_global_seed


@pytest.mark.math
def test_numpy_seed_byte_identical() -> None:
    set_global_seed(SEED)
    a = np.random.rand(1000)
    set_global_seed(SEED)
    b = np.random.rand(1000)
    assert np.array_equal(a, b), "np.random.rand diverged across reseed"


@pytest.mark.math
def test_python_random_seed_byte_identical() -> None:
    set_global_seed(SEED)
    a = [random.random() for _ in range(100)]
    set_global_seed(SEED)
    b = [random.random() for _ in range(100)]
    assert a == b, "random.random() diverged across reseed"


@pytest.mark.math
def test_torch_seed_byte_identical_when_available() -> None:
    pytest.importorskip("torch")
    import torch  # pyright: ignore[reportMissingImports]

    set_global_seed(SEED)
    a = torch.rand(1000)
    set_global_seed(SEED)
    b = torch.rand(1000)
    assert torch.equal(a, b), "torch.rand diverged across reseed"


@pytest.mark.math
def test_custom_seed_changes_stream() -> None:
    r"""Different seeds must produce different streams (sanity guard against a
    no-op `set_global_seed`)."""
    set_global_seed(seed=42)
    a = np.random.rand(100)
    set_global_seed(seed=43)
    b = np.random.rand(100)
    assert not np.array_equal(a, b), "different seeds produced identical streams"
