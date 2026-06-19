"""Warm-cache latency target: `EpiSpectra.score()` ≤ 5 s once artifacts are
loaded (docs/v2_06 §4).

This test is **gated on the presence of M3 artifacts and a feature parquet**
because it depends on real data. On a fresh repo (no artifacts), it skips.
"""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from epispectra import EpiSpectra
from epispectra.facade import (
    ARTIFACT_LIGHTGBM,
    ARTIFACT_MONDRIAN,
    ARTIFACT_STANDARDIZER,
    DEFAULT_FEATURES_PARQUET,
)
from epispectra.util.paths import ARTIFACTS_ROOT


def _artifacts_available() -> bool:
    return all(
        [
            (ARTIFACTS_ROOT / ARTIFACT_LIGHTGBM).exists(),
            (ARTIFACTS_ROOT / ARTIFACT_STANDARDIZER).exists(),
            (ARTIFACTS_ROOT / ARTIFACT_MONDRIAN).exists(),
            DEFAULT_FEATURES_PARQUET.exists(),
        ]
    )


@pytest.mark.slow
@pytest.mark.skipif(
    not _artifacts_available(),
    reason="M3 artifacts not present; run scripts/train_full_pipeline.py first.",
)
def test_warm_cache_latency_under_5s(tmp_path: Path) -> None:
    """After lazy-load, the second score() call must complete within 5 s.

    Picks the first (variant, tissue) row from the parquet so the test
    works on whatever real dataset is available.
    """
    import polars as pl

    es = EpiSpectra()
    df = pl.read_parquet(DEFAULT_FEATURES_PARQUET).head(1)
    variant_id = df["variant_id"][0]
    tissue = df["tissue"][0]

    # First call warms the cache (artifact load)
    _ = es.score(variant_id, tissue=tissue)

    # Second call should hit the warm artifact cache
    t0 = time.time()
    _ = es.score(variant_id, tissue=tissue)
    elapsed = time.time() - t0

    assert elapsed <= 5.0, f"warm-cache latency {elapsed:.2f}s exceeds 5s target"
