r"""Build the central DuckDB file (views over interim parquet).

Run after `scripts/build_variant_universe.py` has populated at least one
parquet folder under `epispectra_data/interim/parquet/`.

uv run python scripts/build_duckdb.py \
  --parquet-root epispectra_data/interim/parquet \
  --db-path epispectra_data/interim/duckdb/epispectra.duckdb \
"""

from __future__ import annotations

from pathlib import Path

import typer

from epispectra.ingest.duckdb_wire import (
    DEFAULT_VIEWS,
    build_central_duckdb,
    count_table,
)
from epispectra.util.logging import append_run_log, get_logger
from epispectra.util.paths import DUCKDB_PATH, INTERIM_ROOT

_LOG = get_logger("build_duckdb")
app = typer.Typer(no_args_is_help=True)


@app.command()
def build(
    parquet_root: Path = typer.Option(INTERIM_ROOT / "parquet", "--parquet-root"),
    db_path: Path = typer.Option(DUCKDB_PATH, "--db-path"),
) -> None:
    r"""Build / refresh the DuckDB views."""
    _LOG.info("Building DuckDB views over %s → %s", parquet_root, db_path)
    con = build_central_duckdb(parquet_root=parquet_root, db_path=db_path)
    try:
        counts: dict[str, int] = {}
        for spec in DEFAULT_VIEWS:
            try:
                counts[spec.name] = count_table(con, spec.name)
            except Exception:
                counts[spec.name] = -1
        _LOG.info("Per-view row counts: %s", counts)
        append_run_log(
            {
                "phase": "M1",
                "step": "build_duckdb",
                "db_path": str(db_path),
                "view_counts": counts,
            }
        )
    finally:
        con.close()


if __name__ == "__main__":
    app()
