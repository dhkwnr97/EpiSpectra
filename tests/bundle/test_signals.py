"""Rank quantiles, the matrix reader and the group tables, on small synthetic matrices."""

import gzip
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
import zstandard
from numpy.typing import NDArray

from epispectra.bundle.reader import GROUP_SIGNAL_SCHEMA, TOP_BIOSAMPLES_SCHEMA
from epispectra.bundle_build.signals import (
    MARKS,
    MatrixLayout,
    MatrixSignalSource,
    SignalMatrix,
    build_biosample_signals,
    build_group_signal,
    build_top_biosamples,
    rank_quantile_u8,
)

# Biosample b1 and b2 are b_cell, h1 is hepatocyte; only b1 has h3k27ac.
BIOSAMPLES = pl.DataFrame(
    {
        "biosample_idx": [0, 1, 2],
        "biosample_id": ["b1", "b2", "h1"],
        "group": ["b_cell", "b_cell", "hepatocyte"],
        **{
            f"has_{mark}": [mark in ("access", "h3k27ac"), mark == "access", mark == "access"]
            for mark in MARKS
        },
    }
)
Q = {"b1": [10, 200, 0, 255], "b2": [13, 100, 0, 0], "h1": [50, 1, 0, 7]}
Q_H3K27AC = {"b1": [90, 5, 0, 1]}


def write_signal(directory: Path, mark: str, biosample_id: str, values: Sequence[int]) -> None:
    path = directory / mark / f"{biosample_id}.u8.zst"
    path.parent.mkdir(parents=True, exist_ok=True)
    data = np.array(values, dtype=np.uint8).tobytes()
    path.write_bytes(zstandard.ZstdCompressor().compress(data))


def read_signal(out_dir: Path, mark: str, biosample_id: str) -> list[int]:
    data = (out_dir / "ccre_signal" / mark / f"{biosample_id}.u8.zst").read_bytes()
    return list(zstandard.ZstdDecompressor().decompress(data))


def make_signals(tmp_path: Path) -> Path:
    directory = tmp_path / "ccre_signal"
    for biosample_id, values in Q.items():
        write_signal(directory, "access", biosample_id, values)
    for biosample_id, values in Q_H3K27AC.items():
        write_signal(directory, "h3k27ac", biosample_id, values)
    return directory


def ccre_table(n: int) -> pl.DataFrame:
    return pl.DataFrame(
        {"ccre_idx": np.arange(n, dtype=np.uint32), "ccre_id": [f"EH38E{i}" for i in range(n)]}
    )


CCRE = ccre_table(4)


class CountingSource:
    def __init__(self, n_biosamples: int) -> None:
        self.ids = [f"s{i}" for i in range(n_biosamples)]
        self.calls = 0

    def biosample_marks(self) -> Iterable[tuple[str, str]]:
        return [(biosample_id, "access") for biosample_id in self.ids]

    def signal(self, biosample_id: str, mark: str, ccre: pl.DataFrame) -> NDArray[np.float32]:
        self.calls += 1
        return np.arange(ccre.height, dtype=np.float32)


def test_rank_quantile_with_ties() -> None:
    assert rank_quantile_u8(np.array([10, 20, 20, 40], dtype=np.float32)).tolist() == [0, 128, 128, 255]  # fmt: skip
    assert rank_quantile_u8(np.array([3, 1, 2], dtype=np.float32)).tolist() == [255, 0, 128]


def test_rank_quantile_of_missing_values() -> None:
    values = np.array([np.nan, 3, np.inf, 1, -np.inf], dtype=np.float32)
    assert rank_quantile_u8(values).tolist() == [0, 255, 0, 0, 0]
    assert rank_quantile_u8(np.array([np.nan, 5], dtype=np.float32)).tolist() == [0, 0]
    assert rank_quantile_u8(np.array([np.nan, np.nan], dtype=np.float32)).tolist() == [0, 0]
    assert rank_quantile_u8(np.array([], dtype=np.float32)).tolist() == []


def test_group_mean_null_and_all(tmp_path: Path) -> None:
    gs = build_group_signal(make_signals(tmp_path), BIOSAMPLES, n_ccre=4)

    def row(g: str, i: int) -> dict[str, Any]:
        return gs.filter((pl.col("group") == g) & (pl.col("ccre_idx") == i)).row(0, named=True)

    assert row("b_cell", 0)["q_access"] == round((Q["b1"][0] + Q["b2"][0]) / 2)
    assert row("hepatocyte", 0)["q_h3k27ac"] is None
    assert row("all", 0)["q_access"] == max(
        row("b_cell", 0)["q_access"], row("hepatocyte", 0)["q_access"]
    )
    assert gs.columns == ["ccre_idx", "group", "q_access", "q_h3k27ac", "q_h3k4me1", "q_h3k4me3", "q_h3k27me3", "q_ctcf"]  # fmt: skip


def test_group_table_types_order_and_all_row_with_nulls(tmp_path: Path) -> None:
    gs = build_group_signal(make_signals(tmp_path), BIOSAMPLES, n_ccre=4)
    assert dict(gs.schema) == GROUP_SIGNAL_SCHEMA
    assert gs["group"].to_list() == ["all"] * 4 + ["b_cell"] * 4 + ["hepatocyte"] * 4
    assert gs["ccre_idx"].to_list() == [0, 1, 2, 3] * 3
    # h3k27ac: only b_cell has it, so "all" is b_cell; ctcf: nobody, so all null.
    assert gs.filter(group="all")["q_h3k27ac"].to_list() == Q_H3K27AC["b1"]
    assert gs["q_ctcf"].null_count() == 12
    # Round half to even, as Python's round: (10+13)/2 = 11.5, (0+255)/2 = 127.5.
    assert gs.filter(group="b_cell")["q_access"].to_list() == [12, 150, 0, 128]


def test_group_signal_rejects_a_file_of_another_length(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="values for 5 cCREs"):
        build_group_signal(make_signals(tmp_path), BIOSAMPLES, n_ccre=5)


def test_build_is_resumable(tmp_path: Path) -> None:
    src = CountingSource(n_biosamples=3)
    assert build_biosample_signals(src, CCRE, tmp_path) == 3 and src.calls == 3
    assert build_biosample_signals(src, CCRE, tmp_path) == 0 and src.calls == 3
    assert read_signal(tmp_path, "access", "s0") == [0, 85, 170, 255]


@pytest.mark.parametrize("ids", [["a/b"], ["a b"], [""], ["A1", "a1"]])
def test_biosample_id_must_be_a_file_name(tmp_path: Path, ids: list[str]) -> None:
    src = CountingSource(0)
    src.ids = ids
    with pytest.raises(ValueError, match="biosample_id"):
        build_biosample_signals(src, CCRE, tmp_path)


def test_top_biosamples_rank(tmp_path: Path) -> None:
    out = build_top_biosamples(make_signals(tmp_path), BIOSAMPLES, n_ccre=4)
    assert dict(out.schema) == TOP_BIOSAMPLES_SCHEMA
    # Score = max(access, h3k27ac): b1 = [90, 200, 0, 255], b2 = Q b2, h1 = Q h1.
    assert out.select("ccre_idx", "rank", "biosample_idx").rows() == [
        (0, 1, 0), (0, 2, 2), (0, 3, 1),
        (1, 1, 0), (1, 2, 1), (1, 3, 2),
        (2, 1, 0), (2, 2, 1), (2, 3, 2),  # all 0: ties go to the lower index
        (3, 1, 0), (3, 2, 2), (3, 3, 1),
    ]  # fmt: skip
    first = out.filter(ccre_idx=0)
    assert first["q_access"].to_list() == [10, 50, 13]
    assert first["q_h3k27ac"].to_list() == [90, None, None]


def test_top_biosamples_leaves_out_who_has_neither_mark(tmp_path: Path) -> None:
    unranked = BIOSAMPLES.with_columns(has_access=pl.Series([True, False, False]))
    out = build_top_biosamples(make_signals(tmp_path), unranked, n_ccre=4, k=3)
    assert out["biosample_idx"].to_list() == [0] * 4 and out["rank"].to_list() == [1] * 4
    none = unranked.with_columns(has_access=pl.lit(False), has_h3k27ac=pl.lit(False))
    empty = build_top_biosamples(tmp_path / "ccre_signal", none, n_ccre=4)
    assert empty.height == 0 and dict(empty.schema) == TOP_BIOSAMPLES_SCHEMA


def test_top_biosamples_keeps_the_k_best_of_many(tmp_path: Path) -> None:
    rng = np.random.default_rng(1)
    n, samples = 200, 9
    values = rng.integers(0, 6, size=(samples, 2, n))  # many ties
    has = rng.random((samples, 2)) < 0.7
    table = pl.DataFrame(
        {
            "biosample_idx": list(range(samples)),
            "biosample_id": [f"s{i}" for i in range(samples)],
            "has_access": has[:, 0],
            "has_h3k27ac": has[:, 1],
        }
    )
    for i in range(samples):
        for j, mark in enumerate(("access", "h3k27ac")):
            write_signal(tmp_path, mark, f"s{i}", values[i, j].tolist())
    out = build_top_biosamples(tmp_path, table.sample(fraction=1.0, shuffle=True, seed=1), n, k=4)
    expected: list[tuple[int, int, int]] = []
    for c in range(n):
        scored = [
            (-max(int(values[i, j, c]) for j in range(2) if has[i, j]), i)
            for i in range(samples)
            if has[i].any()
        ]
        expected += [(c, r + 1, i) for r, (_, i) in enumerate(sorted(scored)[:4])]
    assert out.select("ccre_idx", "rank", "biosample_idx").rows() == expected


# The matrix reader.

CCRES = ccre_table(6)
# Rows in another order than the table, one row that is not a cCRE; EH38E5 has no row.
ROW_KEYS = ["EH38E3", "EH38E0", "EH38E9", "EH38E4", "EH38E1", "EH38E2"]
VALUES = {
    "F1": ["3", "0", "9", "4", "1", "2"],
    "F2": ["30", "NA", "90", "40", "10", "20"],
    "junk": ["x", "y", "z", "x", "y", "z"],
    "F3": ["5", "5", "5", "-", "5", "5"],
}
COLUMNS = {"F1": "s1", "F2": "s2", "F3": "s3", "F9": "s9"}
EXPECTED = {
    "s1": [0.0, 1.0, 2.0, 3.0, 4.0, np.nan],
    "s2": [np.nan, 10.0, 20.0, 30.0, 40.0, np.nan],
    "s3": [5.0, 5.0, 5.0, 5.0, np.nan, np.nan],
}
LAYOUT = MatrixLayout(key_kind="ccre", key_column=0, missing=("NA", "-"))


def write_text(path: Path, lines: Sequence[str]) -> Path:
    data = ("\n".join(lines) + "\n").encode()
    path.write_bytes(gzip.compress(data, mtime=0) if path.suffix == ".gz" else data)
    return path


def matrix_lines(header: bool = True, keys: bool = True, delimiter: str = "\t") -> list[str]:
    lines: list[str] = []
    if header:
        lines.append(delimiter.join((["accession"] if keys else []) + list(VALUES)))
    for i, key in enumerate(ROW_KEYS):
        fields = ([key] if keys else []) + [column[i] for column in VALUES.values()]
        lines.append(delimiter.join(fields))
    return lines


def source(
    tmp_path: Path,
    lines: Sequence[str] | None = None,
    layout: MatrixLayout = LAYOUT,
    columns: dict[str, str] | None = None,
    **options: Any,
) -> MatrixSignalSource:
    path = tmp_path / "matrix.txt.gz"
    if not path.exists():
        write_text(path, matrix_lines() if lines is None else lines)
    matrix = SignalMatrix("access", path, layout, COLUMNS if columns is None else columns)
    return MatrixSignalSource([matrix], tmp_path / "scratch", **options)


def assert_signals(src: MatrixSignalSource, ccre: pl.DataFrame = CCRES) -> None:
    for biosample_id, expected in EXPECTED.items():
        values = src.signal(biosample_id, "access", ccre)
        assert values.dtype == np.float32
        np.testing.assert_array_equal(values, np.array(expected, dtype=np.float32))


# One row per block, two, and everything in one.
@pytest.mark.parametrize("block_bytes", [1, 24, 1 << 20])
def test_matrix_is_joined_by_accession_and_counted(tmp_path: Path, block_bytes: int) -> None:
    src = source(tmp_path, block_bytes=block_bytes)
    assert src.biosample_marks() == [("s1", "access"), ("s2", "access"), ("s3", "access")]
    assert_signals(src)
    report = src.report("access")
    assert (report.matrix_rows, report.matched_rows, report.rows_not_in_ccre) == (6, 5, 1)
    assert report.ccre_without_row == 1
    assert report.unmapped_columns == 1
    assert report.biosamples_without_column == ("s9",)


def test_matrix_with_separate_labels_and_keys_and_commas(tmp_path: Path) -> None:
    layout = MatrixLayout(
        key_kind="ccre",
        keys_file=write_text(tmp_path / "keys.txt", ROW_KEYS),
        labels_file=write_text(tmp_path / "labels.txt.gz", list(VALUES)),
        delimiter=",",
        missing=("NA", "-"),
    )
    assert_signals(source(tmp_path, matrix_lines(False, False, ","), layout))


def test_matrix_keyed_in_another_column_with_labels_file(tmp_path: Path) -> None:
    lines = [
        f"{line.split(chr(9), 1)[1]}\t{line.split(chr(9), 1)[0]}" for line in matrix_lines(False)
    ]
    layout = MatrixLayout(
        key_kind="ccre",
        key_column=4,
        labels_file=write_text(tmp_path / "labels.txt", list(VALUES)),
        missing=("NA", "-"),
    )
    assert_signals(source(tmp_path, lines, layout))


def test_matrix_keyed_by_rdhs_goes_through_the_bed(tmp_path: Path) -> None:
    rdhs = [f"EH38D{key.removeprefix('EH38E')}" for key in ROW_KEYS]
    lines = matrix_lines()
    lines[1:] = [
        f"{d}\t{line.split(chr(9), 1)[1]}" for d, line in zip(rdhs, lines[1:], strict=True)
    ]
    bed = write_text(
        tmp_path / "ccre.bed",
        [f"chr1\t{i}\t{i + 1}\tEH38D{i}\tEH38E{i}\tdELS" for i in range(6)]
        + ["chrX\t1\t2\tEH38D9\tEH38E9\tdELS"],
    )
    layout = MatrixLayout(key_kind="rdhs", key_column=0, missing=("NA", "-"))
    src = source(tmp_path, lines, layout, bed=bed)
    assert_signals(src)
    assert src.report("access").rows_not_in_ccre == 1
    with pytest.raises(ValueError, match="needs the cCRE BED"):
        source(tmp_path, lines, layout)


def test_three_error_cases(tmp_path: Path) -> None:
    no_rows = source(
        tmp_path, layout=MatrixLayout(key_kind="ccre", key_column=0, missing=("NA", "-"))
    )
    with pytest.raises(ValueError, match="no row matches"):
        no_rows.signal("s1", "access", CCRES.with_columns(ccre_id=pl.col("ccre_id") + "x"))
    with pytest.raises(ValueError, match="no column label is in the column map"):
        source(tmp_path, columns={"other": "s1"}).biosample_marks()
    with pytest.raises(ValueError, match="both map to 's1'"):
        source(tmp_path, columns={"F1": "s1", "F2": "s1"}).biosample_marks()


def twice(lines: list[str]) -> list[str]:
    return [*lines, lines[-1]]


def word(lines: list[str]) -> list[str]:
    return [*lines[:-1], lines[-1].replace("\t2\t", "\ttwo\t")]


def longer_row(lines: list[str]) -> list[str]:
    return [*lines[:-1], lines[-1] + "\t1"]


def short_header(lines: list[str]) -> list[str]:
    return [lines[0].split("\t", 1)[1], *lines[1:]]


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (twice, "two rows"),
        (word, r"matrix\.txt\.gz.*two"),
        (longer_row, r"matrix\.txt\.gz"),
        (short_header, "header has 4 fields"),
    ],
)
def test_matrix_that_does_not_fit_its_layout(
    tmp_path: Path, change: Callable[[list[str]], list[str]], message: str
) -> None:
    src = source(tmp_path, change(matrix_lines()))
    with pytest.raises(ValueError, match=message):
        src.signal("s1", "access", CCRES)
    assert not (tmp_path / "scratch" / "access.done.json").exists()


def test_ccre_idx_must_number_the_table(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="ccre_idx"):
        source(tmp_path).signal("s1", "access", CCRES.with_columns(ccre_idx=pl.col("ccre_idx") + 1))


def test_layout_and_marks_are_checked(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="exactly one"):
        MatrixLayout(key_kind="ccre")
    matrix = SignalMatrix("h3k4me1", tmp_path / "m.gz", LAYOUT, COLUMNS)
    with pytest.raises(ValueError, match="not built"):
        MatrixSignalSource([matrix], tmp_path)
    with pytest.raises(ValueError, match="biosample_id"):
        source(tmp_path, columns={"F1": "../s1"})


def test_a_pass_is_resumed_and_the_matrix_read_once(tmp_path: Path) -> None:
    assert_signals(source(tmp_path))
    done = tmp_path / "scratch" / "access.done.json"
    stamp = done.stat().st_mtime_ns
    assert_signals(source(tmp_path))
    assert done.stat().st_mtime_ns == stamp


def test_an_interrupted_pass_starts_again(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def interrupt(*args: object, **kwargs: object) -> None:
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(np, "save", interrupt)  # after the values, before the done marker
        with pytest.raises(KeyboardInterrupt):
            source(tmp_path).signal("s1", "access", CCRES)
    assert (tmp_path / "scratch" / "access.values.f32").is_file()
    assert not (tmp_path / "scratch" / "access.done.json").exists()
    assert_signals(source(tmp_path))


def test_a_gzip_file_of_several_members_is_read_whole(tmp_path: Path) -> None:
    lines = matrix_lines()
    parts = ["\n".join(lines[:3]) + "\n", "\n".join(lines[3:]) + "\n"]
    data = b"".join(gzip.compress(part.encode(), mtime=0) for part in parts)
    (tmp_path / "matrix.txt.gz").write_bytes(data)
    assert_signals(source(tmp_path))


def test_a_truncated_download_is_an_error(tmp_path: Path) -> None:
    path = write_text(tmp_path / "matrix.txt.gz", matrix_lines())
    path.write_bytes(path.read_bytes()[:-12])
    with pytest.raises(ValueError, match=r"matrix\.txt\.gz"):
        source(tmp_path).signal("s1", "access", CCRES)
    assert not (tmp_path / "scratch" / "access.done.json").exists()


def test_scratch_is_removed_when_all_outputs_are_written(tmp_path: Path) -> None:
    out = tmp_path / "out"
    assert build_biosample_signals(source(tmp_path), CCRES, out) == 3
    assert sorted(p.name for p in (tmp_path / "scratch").iterdir()) == ["access.released.json"]
    assert (tmp_path / "matrix.txt.gz").is_file()  # kept unless asked
    assert read_signal(out, "access", "s1") == [0, 64, 128, 191, 255, 0]
    again = source(tmp_path)
    assert build_biosample_signals(again, CCRES, out) == 0
    assert not (tmp_path / "scratch" / "access.values.f32").exists()
    assert again.report("access").matched_rows == 5


def test_matrix_is_deleted_only_on_request_and_resume_still_works(tmp_path: Path) -> None:
    out = tmp_path / "out"
    src = source(tmp_path, delete_matrices=True)
    assert build_biosample_signals(src, CCRES, out) == 3
    assert not (tmp_path / "matrix.txt.gz").exists()
    matrix = SignalMatrix("access", tmp_path / "matrix.txt.gz", LAYOUT, COLUMNS)
    later = MatrixSignalSource([matrix], tmp_path / "scratch")
    assert build_biosample_signals(later, CCRES, out) == 0
    (out / "ccre_signal" / "access" / "s2.u8.zst").unlink()
    with pytest.raises(FileNotFoundError, match=r"matrix\.txt\.gz"):
        build_biosample_signals(later, CCRES, out)


def test_two_builds_give_the_same_outputs(tmp_path: Path) -> None:
    results: list[tuple[list[bytes], pl.DataFrame, pl.DataFrame]] = []
    for name, block_bytes in (("one", 1), ("two", 1 << 20)):
        directory = tmp_path / name
        directory.mkdir()
        build_biosample_signals(source(directory, block_bytes=block_bytes), CCRES, directory)
        signal_dir = directory / "ccre_signal"
        table = BIOSAMPLES.with_columns(biosample_id=pl.Series(["s1", "s2", "s3"]))
        table = table.with_columns(has_h3k27ac=pl.lit(False))
        results.append(
            (
                [p.read_bytes() for p in sorted(signal_dir.rglob("*.zst"))],
                build_group_signal(signal_dir, table, 6),
                build_top_biosamples(signal_dir, table, 6),
            )
        )
    assert results[0][0] == results[1][0]
    assert results[0][1].equals(results[1][1]) and results[0][2].equals(results[1][2])
