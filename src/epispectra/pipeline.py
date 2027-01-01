"""The context that every stage receives."""

import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import polars as pl

from epispectra.config import Config
from epispectra.schemas import atomic_path, validate_columns, write_parquet_atomic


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

    def write_json(self, name: str, obj: Mapping[str, Any]) -> None:
        """Write ``obj`` as JSON atomically; NaN and infinities are an error."""
        text = json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n"
        with atomic_path(self.path(name)) as temporary:
            temporary.write_text(text, encoding="utf-8", newline="\n")

    def read_json(self, name: str) -> dict[str, Any]:
        """The object in a JSON file of the run directory."""
        data: object = json.loads(self.path(name).read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"{name} does not hold a JSON object")
        return cast(dict[str, Any], data)
