"""DuckDB view-build → query round-trip.

Builds a tiny `variants` parquet, registers a DuckDB view over it, and round-
trips back to a Polars DataFrame.
"""

from __future__ import annotations

from pathlib import Path

import polars as pl

from epispectra.ingest.duckdb_wire import (
    ViewSpec,
    build_central_duckdb,
    count_table,
    query_variants,
)
from epispectra.ingest.parquet_writer import write_parquet_atomic


def test_duckdb_view_over_variants_parquet(tmp_path: Path) -> None:
    parquet_root = tmp_path / "parquet"
    db_path = tmp_path / "epispectra.duckdb"

    # Write a tiny canonical-shape `variants` parquet.
    variants = pl.DataFrame(
        {
            "variant_id": ["chr1_100_A_G", "chr2_200_C_T", "chr8_300_G_A"],
            "chromosome": ["chr1", "chr2", "chr8"],
            "position": [100, 200, 300],
            "ref": ["A", "C", "G"],
            "alt": ["G", "T", "A"],
            "source_dataset": ["test", "test", "test"],
        }
    )
    write_parquet_atomic(variants, parquet_root / "variants" / "test.parquet")

    views = (ViewSpec("variants", "variants/*.parquet"),)
    con = build_central_duckdb(parquet_root=parquet_root, db_path=db_path, views=views)
    try:
        assert count_table(con, "variants") == 3

        chr1_chr2 = query_variants(con, chromosomes=("chr1", "chr2"))
        assert chr1_chr2.height == 2
        assert set(chr1_chr2["chromosome"].to_list()) == {"chr1", "chr2"}

        chr8 = query_variants(con, chromosomes=("chr8",))
        assert chr8.height == 1
        assert chr8["variant_id"][0] == "chr8_300_G_A"
    finally:
        con.close()


def test_duckdb_handles_missing_parquet_glob(tmp_path: Path) -> None:
    """A view whose glob matches no parquet must not abort the build."""
    parquet_root = tmp_path / "parquet_empty"
    parquet_root.mkdir()
    db_path = tmp_path / "empty.duckdb"

    views = (ViewSpec("variants", "variants/*.parquet"),)
    con = build_central_duckdb(parquet_root=parquet_root, db_path=db_path, views=views)
    try:
        # No view created → row-count query fails; that is acceptable.
        # The build itself must NOT have raised.
        pass
    finally:
        con.close()


def test_atomic_parquet_writer_dataframe(tmp_path: Path) -> None:
    df = pl.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]})
    target = tmp_path / "nested" / "out.parquet"
    write_parquet_atomic(df, target)
    assert target.exists()
    assert not target.with_suffix(target.suffix + ".tmp").exists()
    back = pl.read_parquet(target)
    assert back.equals(df)


def test_atomic_parquet_writer_lazyframe(tmp_path: Path) -> None:
    lf = pl.LazyFrame({"a": [1, 2, 3, 4]})
    target = tmp_path / "lazy.parquet"
    write_parquet_atomic(lf, target)
    back = pl.read_parquet(target)
    assert back.height == 4
