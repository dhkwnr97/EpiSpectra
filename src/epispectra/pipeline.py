"""The context that every stage receives."""

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import polars as pl

from epispectra.config import Config
from epispectra.schemas import validate_columns, write_parquet_atomic


@dataclass
class RunContext:
    """Config, run directory and log of one run.

    ``name`` in the methods is a file name inside the run directory, with its suffix.
    """

    cfg: Config
    run_dir: Path
    log: logging.Logger
    secrets: tuple[str, ...] = ()

    def path(self, name: str) -> Path:
        return self.run_dir / name

    def read(self, name: str, required: Sequence[str]) -> pl.DataFrame:
        """Read a parquet table and check that it has the ``required`` columns."""
        df = pl.read_parquet(self.path(name))
        validate_columns(df, required, name)
        return df

    def write(self, name: str, df: pl.DataFrame, required: Sequence[str]) -> None:
        """Check the ``required`` columns, then write the table atomically."""
        validate_columns(df, required, name)
        write_parquet_atomic(df, self.path(name))
