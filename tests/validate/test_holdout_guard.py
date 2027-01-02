"""The one place where chr8 and chr22 can be read."""
# pyright: reportMissingParameterType=false, reportUnknownParameterType=false

import logging

import polars as pl
import pytest

from epispectra.validate.report import InputLoader, record_holdout_use


def test_second_holdout_use_needs_a_reason(tmp_path):
    log = tmp_path / "holdout_log.tsv"
    assert record_holdout_use(log, "v1", "ab" * 32, None) == 1
    with pytest.raises(ValueError, match="reason"):
        record_holdout_use(log, "v1", "ab" * 32, None)
    assert record_holdout_use(log, "v1", "ab" * 32, "recomputed after a change of the annotation set") == 2 and len(log.read_text().splitlines()) == 3


def test_log_rows_and_refusals(tmp_path):
    log = tmp_path / "holdout_log.tsv"
    record_holdout_use(log, "v1,v6", "cd" * 32, None)
    with pytest.raises(ValueError, match="reason"):
        record_holdout_use(log, "v3", "cd" * 32, "  \t ")  # another item is still a second use
    record_holdout_use(log, "v3", "cd" * 32, "two\tparts\nof a reason")
    lines = log.read_bytes().decode().split("\n")
    assert lines[0] == "date\titems\ttheta_sha256\treason" and lines[-1] == ""
    assert lines[1].split("\t")[1:] == ["v1,v6", "cd" * 32, ""]
    assert lines[2].split("\t")[1:] == ["v3", "cd" * 32, "two parts of a reason"]
    other = tmp_path / "other.tsv"
    other.write_text("something else\n", encoding="utf-8")
    with pytest.raises(ValueError, match="not a hold-out log"):
        record_holdout_use(other, "v1", "cd" * 32, "reason")
    assert other.read_text(encoding="utf-8") == "something else\n"


def _inputs() -> pl.DataFrame:
    chroms = ["chr2", "chr8", "8", "chr22", "22", "CHR8", "X", "chr80"]
    return pl.DataFrame({"chrom": chroms, "variant_id": [f"{c}:1:A:C" for c in chroms], "i": range(8)})


@pytest.mark.parametrize("suffix", ["parquet", "tsv", "csv"])
@pytest.mark.parametrize("columns", [("chrom", "variant_id", "i"), ("variant_id", "i")])
def test_loader_drops_the_holdout_rows(tmp_path, suffix, columns):
    path = tmp_path / f"input.{suffix}"
    data = _inputs().select(columns)
    if suffix == "parquet":
        data.write_parquet(path)
    else:
        data.write_csv(path, separator="\t" if suffix == "tsv" else ",")
    assert InputLoader().table(path)["i"].to_list() == [0, 6]
    loader = InputLoader()
    loader.open_holdout(tmp_path / "log.tsv", "v1", "ab" * 32, None)
    assert loader.table(path)["i"].to_list() == list(range(8))


def test_loader_stays_closed_when_the_use_is_not_recorded(tmp_path):
    log = tmp_path / "log.tsv"
    record_holdout_use(log, "v1", "ab" * 32, None)
    loader = InputLoader()
    with pytest.raises(ValueError, match="reason"):
        loader.open_holdout(log, "v1", "ab" * 32, None)
    assert not loader.holdout and not loader.allows("chr8") and loader.allows("chr2")


def test_loader_refuses_a_table_without_chromosomes(tmp_path):
    path = tmp_path / "input.tsv"
    pl.DataFrame({"x": [1]}).write_csv(path, separator="\t")
    with pytest.raises(ValueError, match="chromosome"):
        InputLoader().table(path)


def test_loader_reads_a_chromosome_column_of_numbers_with_a_late_letter(tmp_path):
    path = tmp_path / "input.tsv"
    chroms = ["2"] * 500 + ["8", "X"]
    pl.DataFrame({"chrom": chroms}).write_csv(path, separator="\t")
    assert InputLoader().table(path)["chrom"].to_list() == ["2"] * 500 + ["X"]


def test_loader_does_not_allow_an_unknown_chromosome():
    loader = InputLoader()
    assert not loader.allows("") and not loader.allows("  ") and loader.allows("X")


def test_loader_takes_the_chromosome_from_the_locus_id(tmp_path):
    ids = ["chr2_100", "chr8_100", "chr22_5", "chr21_9"]
    pl.DataFrame({"locus_id": ids, "i": range(4)}).write_parquet(tmp_path / "loci.parquet")
    assert InputLoader().table(tmp_path / "loci.parquet")["i"].to_list() == [0, 3]


@pytest.mark.parametrize(
    "name",
    ["8.0", "2.0", "chr 8", "NC_000008.11", "chr8_KI270810v1_alt", "NaN", "chr8", "CHR8", "08", "22", "chr80", "23", "0", "chrUn"],
)
def test_allows_only_listed_names(name):
    assert not InputLoader().allows(name)


@pytest.mark.parametrize("name", ["1", "chr2", "CHR21", " 7 ", "07", "X", "chrX", "y", "M", "MT", "chrMT"])
def test_allows_the_listed_names(name):
    assert InputLoader().allows(name)


def _table(tmp_path, chroms: pl.Series, loader: InputLoader | None = None) -> list[int]:
    pl.DataFrame({"chrom": chroms, "i": range(len(chroms))}).write_parquet(tmp_path / "t.parquet")
    return (loader or InputLoader()).table(tmp_path / "t.parquet")["i"].to_list()


def _warnings(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]


@pytest.mark.parametrize("dtype", [pl.Float64, pl.Float32, pl.Int64, pl.UInt8])
def test_a_column_of_whole_numbers_is_read_as_integers(tmp_path, caplog, dtype):
    assert _table(tmp_path, pl.Series([2, 8, 22, 1, None], dtype=dtype)) == [0, 3]
    (message,) = _warnings(caplog)  # the row without a chromosome; chr8 and chr22 are not counted
    assert "1 row" in message


@pytest.mark.parametrize("other", [2.5, float("nan"), float("inf")])
def test_a_float_column_with_another_value_lets_no_row_through(tmp_path, caplog, other):
    assert _table(tmp_path, pl.Series([2.0, 8.0, 22.0, other])) == []
    (message,) = _warnings(caplog)
    assert "4 row" in message and "8.0" in message


def test_the_warning_counts_the_unrecognised_rows_and_gives_five_examples(tmp_path, caplog):
    odd = ["chr 8", "NC_000008.11", "chr8_KI270810v1_alt", "NaN", "8.0", "chrUn", "zz"]
    chroms = pl.Series(["CHR8", "08", "chr22", "chrX", "MT", "3", *odd, "chr 8"])
    assert _table(tmp_path, chroms) == [3, 4, 5]
    (message,) = _warnings(caplog)
    assert "8 row" in message
    assert sum(repr(name) in message for name in odd) == 5


def test_the_traitgym_spelling_passes_without_a_warning(tmp_path, caplog):
    assert _table(tmp_path, pl.Series(["1", "2", "8", "21", "22", "X"])) == [0, 1, 3, 5]
    assert not _warnings(caplog)


def test_everything_passes_once_the_holdout_is_open(tmp_path, caplog):
    loader = InputLoader()
    loader.open_holdout(tmp_path / "log.tsv", "v1", "ab" * 32, None)
    assert _table(tmp_path, pl.Series([2.5, 8.0, float("nan")]), loader) == [0, 1, 2]
    assert loader.allows("NC_000008.11") and not _warnings(caplog)
