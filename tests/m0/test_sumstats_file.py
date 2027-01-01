"""The block-wise parser gives the table that parsing the whole file gives."""

import gc
import gzip
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from epispectra.m0 import sumstats_file
from epispectra.m0.harmonize import STANDARD, read_sumstats

_HEADER = ["chromosome", "base_pair_location", "effect_allele", "other_allele", "note"]
_FIELDS = ["1", "x", "", '"q"', '"a{sep}b"', '"two\nlines"', '""', '"say ""no"""']


@pytest.fixture(autouse=True)
def small_blocks(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sumstats_file, "_BLOCK", 64)


def _expected(path: Path, separator: str) -> pl.DataFrame:
    """The standard columns as polars reads them from the whole file."""
    table = pl.read_csv(path, separator=separator, infer_schema=False)
    columns = {"chrom": "chromosome", "ea": "effect_allele", "nea": "other_allele"}
    return table.select(pl.col(source).str.strip_chars().alias(n) for n, source in columns.items())


def _write(path: Path, data: bytes, compress: bool) -> Path:
    # Two gzip members, as bgzip writes them.
    half = len(data) // 2
    path.write_bytes(gzip.compress(data[:half]) + gzip.compress(data[half:]) if compress else data)
    return path


@pytest.mark.parametrize("separator", ["\t", ","])
@pytest.mark.parametrize("compress", [False, True])
@pytest.mark.parametrize("seed", range(5))
def test_quoted_fields_across_blocks(
    tmp_path: Path, separator: str, compress: bool, seed: int
) -> None:
    rng = np.random.default_rng(seed)
    fields = [field.format(sep=separator) for field in _FIELDS]
    rows = [separator.join(str(f) for f in rng.choice(fields, len(_HEADER))) for _ in range(80)]
    end = "\r\n" if seed % 2 else "\n"
    text = end.join([separator.join(_HEADER), *rows]) + ("" if seed == 3 else end)
    path = _write(tmp_path / "s", text.encode("utf-8-sig" if seed == 4 else "utf-8"), compress)
    assert len(list(sumstats_file.delimited_tables(path, separator))) > 3
    out = read_sumstats(path, {})
    assert_frame_equal(out.select("chrom", "ea", "nea"), _expected(path, separator))


def test_quotes_inside_a_field_are_read_by_the_whole_file_parser(tmp_path: Path) -> None:
    rows = [["1", str(i), "A", "C", "x"] for i in range(30)]
    rows[20][4] = 'x"y"z'
    path = tmp_path / "s.tsv"
    path.write_text("".join("\t".join(r) + "\n" for r in [_HEADER, *rows]), encoding="utf-8")
    with pytest.raises(sumstats_file.IrregularQuotingError):
        list(sumstats_file.delimited_tables(path, "\t"))
    out = read_sumstats(path, {})
    assert out.height == 30 and out.columns == list(STANDARD)
    assert_frame_equal(out.select("chrom", "ea", "nea"), _expected(path, "\t"))


def _live_tables() -> list[pl.DataFrame]:
    gc.collect()
    return [item for item in gc.get_objects() if isinstance(item, pl.DataFrame)]


def test_no_parsed_part_is_held_while_the_whole_file_is_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows = [["1", str(i), "A", "C", "x"] for i in range(30)]
    rows[-1][4] = 'x"'  # known to be irregular only at the end of the file
    path = tmp_path / "s.tsv"
    path.write_text("".join("\t".join(r) + "\n" for r in [_HEADER, *rows]), encoding="utf-8")
    before = {id(table) for table in _live_tables()}
    held: list[int] = []  # tables alive when a read of the whole file starts
    read_csv = pl.read_csv

    def spy(source: Any, *args: Any, **kwargs: Any) -> pl.DataFrame:
        if isinstance(source, Path):
            held.append(sum(id(table) not in before for table in _live_tables()))
        return read_csv(source, *args, **kwargs)

    monkeypatch.setattr(pl, "read_csv", spy)
    assert read_sumstats(path, {}).height == 30
    assert held == [0]


def test_a_line_with_too_many_fields_in_a_later_block_is_an_error(tmp_path: Path) -> None:
    rows = [["1", str(i), "A", "C", "x"] for i in range(30)]
    rows[25].append("extra")
    path = tmp_path / "s.tsv"
    path.write_text("".join("\t".join(r) + "\n" for r in [_HEADER, *rows]), encoding="utf-8")
    with pytest.raises(pl.exceptions.ComputeError, match="more fields"):
        read_sumstats(path, {})


def test_ragged_whitespace_line_is_numbered_over_all_blocks(tmp_path: Path) -> None:
    rows = [["1", str(i), "A", "C", "x"] for i in range(30)]
    rows[25].pop()
    path = tmp_path / "s.txt"
    path.write_text("".join("  ".join(r) + "\n" for r in [_HEADER, *rows]), encoding="utf-8")
    with pytest.raises(ValueError, match="data line 26 does not have 5 fields"):
        read_sumstats(path, {})


@pytest.mark.parametrize("separator", ["\t", " "])
def test_blank_lines_and_a_header_alone(tmp_path: Path, separator: str) -> None:
    path = tmp_path / "s"
    header = separator.join(_HEADER)
    path.write_text(header, encoding="utf-8")
    assert read_sumstats(path, {}).shape == (0, len(STANDARD))
    row = separator.join(["1", "5", "A", "C", "x"])
    path.write_text(f"{header}\n" + "\n" * 200 + f"{row}\n" + "\n" * 200, encoding="utf-8")
    out = read_sumstats(path, {})
    if separator == " ":
        assert out["pos"].to_list() == ["5"]
    else:
        expected = pl.read_csv(path, separator=separator, infer_schema=False)
        assert out["pos"].to_list() == expected["base_pair_location"].to_list()
