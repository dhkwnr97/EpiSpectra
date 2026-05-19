"""Liftover signature + error handling.

We can't ship a real hg19→hg38 chain file in the repo (≈ 200 MB). We test the
guard rails — error on missing chain, error on missing columns, and the
optional-import path — without invoking pyliftover end-to-end.
"""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

from epispectra.data.liftover import liftover_hg19_to_hg38


def test_liftover_raises_on_missing_chain(tmp_path: Path) -> None:
    df = pl.DataFrame({"chromosome": ["chr1"], "position": [12345]})
    with pytest.raises((FileNotFoundError, ImportError)):
        liftover_hg19_to_hg38(df, chain_path=tmp_path / "nope.chain.gz")


def test_liftover_raises_on_missing_columns(tmp_path: Path) -> None:
    chain_stub = tmp_path / "fake.chain.gz"
    chain_stub.write_bytes(b"")
    df = pl.DataFrame({"chrom": ["chr1"], "pos": [12345]})
    with pytest.raises((KeyError, ImportError, FileNotFoundError)):
        liftover_hg19_to_hg38(df, chain_path=chain_stub)
