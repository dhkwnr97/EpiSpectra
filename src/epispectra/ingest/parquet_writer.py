"""Atomic Parquet writer.

Every parquet output goes through `write_parquet_atomic` so that a partial /
crashed write never leaves a half-written file at the canonical path. Pattern:
write to `<path>.tmp`, then `os.replace` (atomic on POSIX, near-atomic on NTFS).

Per Context7 (polars 1.x): `sink_parquet` supports streaming for large
LazyFrames; `write_parquet` materializes. We expose both via one entry point.
"""

from __future__ import annotations

import os
from pathlib import Path

import polars as pl


def write_parquet_atomic(
    df: pl.DataFrame | pl.LazyFrame,
    path: Path,
    compression: str = "zstd",
    statistics: bool = True,
    streaming: bool = False,
) -> Path:
    """Write a DataFrame or LazyFrame to Parquet atomically.

    Parameters
    ----------
    df:
        Polars DataFrame (eager) or LazyFrame (lazy / streaming).
    path:
        Final target path. Parent directories are created if missing.
    compression:
        Parquet compression codec; default `"zstd"` for size/speed balance.
    statistics:
        Whether to write column statistics (enables predicate pushdown on
        downstream `scan_parquet`). Default `True`.
    streaming:
        Only relevant for `LazyFrame`. If True, calls `sink_parquet` with the
        streaming engine (out-of-RAM friendly). Default False.

    Returns
    -------
    Path
        The final target path (same as the `path` argument; returned for chaining).

    Raises
    ------
    TypeError
        If `df` is neither `pl.DataFrame` nor `pl.LazyFrame`.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")

    if isinstance(df, pl.LazyFrame):
        if streaming:
            df.sink_parquet(
                tmp,
                compression=compression,
                statistics=statistics,
            )
        else:
            df.collect().write_parquet(
                tmp,
                compression=compression,
                statistics=statistics,
            )
    elif isinstance(df, pl.DataFrame):
        df.write_parquet(
            tmp,
            compression=compression,
            statistics=statistics,
        )
    else:
        raise TypeError(
            f"write_parquet_atomic expects polars DataFrame or LazyFrame, got {type(df).__name__}"
        )

    os.replace(tmp, path)
    return path
