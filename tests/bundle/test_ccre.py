"""The cCRE table from a small synthetic BED file."""

import gzip
from collections.abc import Sequence
from pathlib import Path

import polars as pl
import pytest

from epispectra.bundle_build.ccre import build_ccre
from tests.fixtures.mini_bundle import MiniBundle

Row = tuple[str, int, int, str, str]


def write_bed(tmp_path: Path, rows: Sequence[Row], name: str = "ccre.bed") -> Path:
    text = "".join("\t".join(map(str, row)) + "\n" for row in rows)
    path = tmp_path / name
    data = text.encode()
    path.write_bytes(gzip.compress(data, mtime=0) if name.endswith(".gz") else data)
    return path


def test_ccre_is_sorted_indexed_autosomal(tmp_path: Path) -> None:
    out = build_ccre(
        write_bed(
            tmp_path,
            [
                ("chr2", 10, 300, "E2", "dELS"),
                ("chr1", 500, 800, "E1", "PLS"),
                ("chrX", 1, 9, "E3", "dELS"),
            ],
        )
    )
    assert out.select("ccre_idx", "ccre_id", "chrom", "ccre_class").rows() == [
        (0, "E1", "chr1", "PLS"),
        (1, "E2", "chr2", "dELS"),
    ]


def test_ccre_order_is_by_number_then_start_end_id(tmp_path: Path) -> None:
    rows: list[Row] = [
        ("chr10", 1, 9, "A", "dELS"),
        ("chr2", 5, 30, "C", "dELS"),
        ("chr2", 5, 20, "D", "dELS"),
        ("chr2", 5, 20, "B", "pELS,CTCF-bound"),
        ("chr22", 1, 9, "F", "PLS"),
        ("chrM", 1, 9, "G", "PLS"),
        ("chr1_random", 1, 9, "H", "PLS"),
    ]
    out = build_ccre(write_bed(tmp_path, rows))
    assert out["ccre_id"].to_list() == ["B", "D", "C", "A", "F"]
    assert out["ccre_idx"].to_list() == [0, 1, 2, 3, 4]
    assert out["ccre_class"][0] == "pELS,CTCF-bound"
    assert build_ccre(write_bed(tmp_path, rows[::-1], "reversed.bed")).equals(out)


def test_ccre_reads_the_registry_layout_with_two_accessions(tmp_path: Path) -> None:
    path = tmp_path / "ccre.bed.gz"
    path.write_bytes(gzip.compress(b"chr1\t1\t9\tEH38D1\tEH38E1\tPLS\n", mtime=0))
    assert build_ccre(path).rows() == [(0, "EH38E1", "chr1", 1, 9, "PLS")]


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("chr1\t1\t9\tA\n", "5 or 6 columns"),
        ("chr1\t1\t9\tA\tPLS\nchr1\t20\t30\tA\tPLS\n", "twice"),
        ("chr1\t9\t9\tA\tPLS\n", "interval"),
        ("chr1\t1\t9\tA\t\n", "empty"),
    ],
)
def test_ccre_rejects_bad_input(tmp_path: Path, text: str, message: str) -> None:
    path = tmp_path / "bad.bed"
    path.write_bytes(text.encode())
    with pytest.raises(ValueError, match=message):
        build_ccre(path)


def test_columns_and_dtypes_match_the_mini_bundle(tmp_path: Path, mini: MiniBundle) -> None:
    built = build_ccre(write_bed(tmp_path, [("chr1", 1, 9, "E1", "PLS")]))
    assert built.schema == pl.read_parquet(mini.root / "ccre.parquet").schema
