"""Central DuckDB query engine over the project's parquet outputs.

Per Context7 (duckdb-python 1.x): `CREATE VIEW … AS SELECT … FROM '*.parquet'`
gives us SQL access without materializing data into the DuckDB file itself.
This keeps `epispectra.duckdb` lightweight (just metadata + views) while the
heavy data stays in Polars-friendly parquet on disk.

Canonical table → parquet mapping (`docs/v2_03 §11.1`):

| Logical table      | Parquet glob                                                |
|--------------------|-------------------------------------------------------------|
| `variants`         | `interim/parquet/variants/*.parquet`                        |
| `epigenome_signal` | `interim/parquet/epigenome_signal/*.parquet`                |
| `contact_edges`    | `interim/parquet/contact_edges/*.parquet`                   |
| `methylation_mqtl` | `interim/parquet/methylation_mqtl/*.parquet`                |
| `gwas_sumstats`    | `interim/parquet/gwas_sumstats/*.parquet`                   |
| `gencode`          | `interim/parquet/gencode/*.parquet`                         |
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import duckdb
import polars as pl

from epispectra.util.logging import get_logger
from epispectra.util.paths import DUCKDB_PATH, INTERIM_ROOT

_LOG = get_logger(__name__)


@dataclass(frozen=True)
class ViewSpec:
    """One DuckDB view definition over a parquet glob."""

    name: str
    parquet_glob: str


# Default view set — keep in sync with docs/v2_03 §11.1.
DEFAULT_VIEWS: tuple[ViewSpec, ...] = (
    ViewSpec("variants", "interim/parquet/variants/*.parquet"),
    ViewSpec("epigenome_signal", "interim/parquet/epigenome_signal/*.parquet"),
    ViewSpec("contact_edges", "interim/parquet/contact_edges/*.parquet"),
    ViewSpec("methylation_mqtl", "interim/parquet/methylation_mqtl/*.parquet"),
    ViewSpec("gwas_sumstats", "interim/parquet/gwas_sumstats/*.parquet"),
    ViewSpec("gencode", "interim/parquet/gencode/*.parquet"),
)


def _relative_parquet_glob(parquet_glob: str) -> str:
    """Normalize a view glob so it is relative to `parquet_root`.

    Default specs are documented as `interim/parquet/<table>/*.parquet`, while
    tests and callers may pass `<table>/*.parquet` directly.
    """
    normalized = parquet_glob.replace("\\", "/")
    prefix = "interim/parquet/"
    if normalized.startswith(prefix):
        return normalized.removeprefix(prefix)
    return normalized


def build_central_duckdb(
    parquet_root: Path = INTERIM_ROOT / "parquet",
    db_path: Path = DUCKDB_PATH,
    views: tuple[ViewSpec, ...] = DEFAULT_VIEWS,
    overwrite: bool = True,
) -> duckdb.DuckDBPyConnection:
    """Build `interim/duckdb/epispectra.duckdb` with views over the parquet root.

    Parameters
    ----------
    parquet_root:
        Directory containing per-table parquet folders. Each view's glob is
        resolved relative to this root.
    db_path:
        Where to write the persistent DuckDB file. Default `INTERIM_ROOT/duckdb/...`.
    views:
        View specs to create. Each spec only contributes a view if at least one
        matching parquet file exists — non-existent globs are reported via the
        log but do not abort the build.
    overwrite:
        If True (default), recreate `db_path` from scratch. If False, open
        existing and refresh the views.

    Returns
    -------
    duckdb.DuckDBPyConnection
        Open connection ready for queries. Caller is responsible for `.close()`.

    Notes
    -----
    We deliberately use `CREATE VIEW`, not `CREATE TABLE AS SELECT`. The latter
    would materialize every row into the DuckDB file, doubling disk usage.
    Views read the parquet files on every query, which DuckDB does fast.
    """
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if overwrite and db_path.exists():
        db_path.unlink()

    _LOG.info(
        "Building DuckDB at %s (parquet_root=%s, %d views)", db_path, parquet_root, len(views)
    )

    con = duckdb.connect(str(db_path))

    for spec in views:
        relative_glob = _relative_parquet_glob(spec.parquet_glob)
        full_glob = (parquet_root / relative_glob).as_posix()
        # Resolve actual files to confirm at least one exists; DuckDB itself
        # would error on a missing glob in some configurations.
        matched = list(parquet_root.glob(relative_glob))
        if not matched:
            _LOG.warning(
                "View %s: no parquet files match %s — skipping",
                spec.name,
                full_glob,
            )
            continue
        try:
            con.execute(
                f'CREATE OR REPLACE VIEW "{spec.name}" AS '
                f"SELECT * FROM read_parquet('{full_glob}')"
            )
            count = con.execute(f'SELECT count(*) FROM "{spec.name}"').fetchone()
            _LOG.info("View %s: %s rows", spec.name, count[0] if count else "?")
        except duckdb.Error as exc:
            _LOG.error("Failed to create view %s: %s", spec.name, exc)

    return con


def query_variants(
    con: duckdb.DuckDBPyConnection,
    chromosomes: tuple[str, ...] | None = None,
    limit: int | None = None,
) -> pl.DataFrame:
    """Return rows from the `variants` view as a Polars DataFrame.

    Convenience wrapper around the canonical `variants` schema. Used by
    M3's CV splitter to fetch the variant table for `assign_locus_id`.
    """
    sql = 'SELECT * FROM "variants"'
    params: list[object] = []
    if chromosomes is not None:
        placeholders = ", ".join(["?"] * len(chromosomes))
        sql += f" WHERE chromosome IN ({placeholders})"
        params.extend(chromosomes)
    if limit is not None:
        sql += f" LIMIT {int(limit)}"
    return con.execute(sql, params).pl()


def count_table(con: duckdb.DuckDBPyConnection, view_name: str) -> int:
    """Return the row count of a DuckDB view as a Python int."""
    row = con.execute(f'SELECT count(*) FROM "{view_name}"').fetchone()
    return int(row[0]) if row else 0
