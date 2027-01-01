"""Per-cCRE signal of each biosample as 8-bit rank quantiles, and its group tables.

The source of the signal is the set of cCRE signal matrices of ENCODE, one gzipped
text file per mark with a row per cCRE and a column per biosample. Their layout is
not confirmed, so the caller describes it (``MatrixLayout``) and maps the column
labels to biosamples; nothing is inferred from the file.

Files are written to ``<out_dir>/ccre_signal/<mark>/<biosample_id>.u8.zst``: one
byte per cCRE in ``ccre_idx`` order, the quantile times 255. A missing value is
stored as 0.
"""

import dataclasses
import gzip
import hashlib
import itertools
import json
import logging
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, Literal, Protocol, runtime_checkable

import numpy as np
import polars as pl
import pyarrow as pa
import zstandard
from numpy.typing import NDArray
from pyarrow import csv
from scipy.stats import rankdata

MARKS = ("access", "h3k27ac", "h3k4me1", "h3k4me3", "h3k27me3", "ctcf")
# ENCODE has no cCRE signal matrix for H3K4me1 and H3K27me3: they stay null.
BUILT_MARKS = ("access", "h3k27ac", "h3k4me3", "ctcf")

_LOG = logging.getLogger(__name__)
_BIOSAMPLE_ID = re.compile(r"[A-Za-z0-9._-]+")
_ZSTD_LEVEL = 9
# Bytes of matrix text parsed at a time; one row has to fit.
_BLOCK_OF_TEXT = 32 << 20


def check_biosample_ids(ids: Iterable[str]) -> None:
    """Fail unless every id can be a file name, on case-insensitive systems too."""
    seen: dict[str, str] = {}
    for biosample_id in ids:
        if not _BIOSAMPLE_ID.fullmatch(biosample_id):
            raise ValueError(
                f"biosample_id {biosample_id!r}: only letters, digits, '.', '_' and '-' are allowed"
            )
        other = seen.setdefault(biosample_id.lower(), biosample_id)
        if other != biosample_id:
            raise ValueError(f"biosample_id {biosample_id!r} and {other!r} differ only in case")


class SignalSource(Protocol):
    def biosample_marks(self) -> Iterable[tuple[str, str]]:
        """The (biosample_id, mark) pairs that the source has."""
        ...

    def signal(self, biosample_id: str, mark: str, ccre: pl.DataFrame) -> NDArray[np.float32]:
        """The signal of every cCRE of ``ccre``, in ``ccre_idx`` order; NaN where missing."""
        ...


@runtime_checkable
class _Releasable(Protocol):
    def release(self, mark: str) -> None: ...


@dataclass(frozen=True)
class MatrixLayout:
    """Where a signal matrix keeps its labels and row keys. Nothing is guessed.

    Exactly one of ``key_column`` (0-based position of the key in every row) and
    ``keys_file`` (one key per line, in the row order of the matrix) is given. The
    column labels are the fields of the first line, or the lines of ``labels_file``
    when it is given, and then the matrix has no header line. In a header line the
    field over the key column is ignored; ``labels_file`` has one line per value
    column, without one for the key column. ``key_kind`` says which accession the
    keys are. A value equal to a token of ``missing`` is a missing value.
    """

    key_kind: Literal["ccre", "rdhs"]
    key_column: int | None = None
    keys_file: Path | None = None
    labels_file: Path | None = None
    delimiter: str = "\t"
    missing: tuple[str, ...] = ("", "NA", "NaN", "nan")

    def __post_init__(self) -> None:
        if self.key_kind not in ("ccre", "rdhs"):
            raise ValueError(f"key_kind {self.key_kind!r} is not 'ccre' or 'rdhs'")
        if (self.key_column is None) == (self.keys_file is None):
            raise ValueError("give exactly one of key_column and keys_file")
        if self.key_column is not None and self.key_column < 0:
            raise ValueError("key_column is a 0-based position")
        if len(self.delimiter) != 1:
            raise ValueError("the delimiter is one character")


@dataclass(frozen=True)
class SignalMatrix:
    """One matrix file. ``columns`` maps a column label to its ``biosample_id``.

    A label that is not in ``columns`` is skipped.
    """

    mark: str
    path: Path
    layout: MatrixLayout
    columns: Mapping[str, str]


@dataclass(frozen=True)
class MatrixReport:
    """What the join of a matrix to the cCRE table and to the column map left over."""

    mark: str
    matrix_rows: int
    matched_rows: int
    rows_not_in_ccre: int
    ccre_without_row: int
    unmapped_columns: int
    biosamples_without_column: tuple[str, ...]


@dataclass(frozen=True)
class _Columns:
    """The mapped columns of a matrix, from its labels alone."""

    n_fields: int
    header_lines: int
    positions: tuple[int, ...]  # field number of each mapped column
    biosamples: tuple[str, ...]  # biosample_id of each mapped column
    unmapped: int
    without_column: tuple[str, ...]


@dataclass(frozen=True)
class _Pass:
    """The scratch files of one matrix that was read to its end."""

    rows: NDArray[np.int64]  # ccre_idx of every matrix row, -1 when not in the table
    blocks: tuple[int, ...]  # number of matrix rows of every block of the value file
    columns: dict[str, int]  # biosample_id -> column of the value file
    n_ccre: int


def _lines(path: Path, count: int | None = None) -> list[str]:
    """The first ``count`` lines of a text file, or all of them; plain or gzip."""
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig") as handle:
        return [line.rstrip("\n") for line in itertools.islice(handle, count)]


def _stamp(path: Path | None) -> list[object] | None:
    if path is None:
        return None
    stat = path.stat()
    return [path.name, stat.st_size, stat.st_mtime_ns]


class MatrixSignalSource:
    """Read each matrix once, and give its columns in ``ccre_idx`` order from scratch files.

    The first ``signal()`` of a mark streams the whole matrix into ``scratch_dir``;
    later calls, also of a later run, read only the scratch files. Scratch files
    get their final state by a done marker that is written last, so an interrupted
    pass is started again. ``release`` removes the scratch files of a mark, and the
    matrix itself only with ``delete_matrices``.

    ``bed`` is the 6-column cCRE BED file, needed for matrices keyed by rDHS
    accession. ``block_bytes`` bounds the values held in memory during the pass.
    """

    def __init__(
        self,
        matrices: Sequence[SignalMatrix],
        scratch_dir: Path,
        bed: Path | None = None,
        *,
        delete_matrices: bool = False,
        block_bytes: int = 256 << 20,
    ) -> None:
        self._matrices: dict[str, SignalMatrix] = {}
        for matrix in matrices:
            if matrix.mark not in BUILT_MARKS:
                raise ValueError(
                    f"mark {matrix.mark!r} is not built; the marks are {', '.join(BUILT_MARKS)}"
                )
            if matrix.mark in self._matrices:
                raise ValueError(f"two matrices for mark {matrix.mark!r}")
            if matrix.layout.key_kind == "rdhs" and bed is None:
                raise ValueError("a matrix keyed by rDHS accession needs the cCRE BED file")
            self._matrices[matrix.mark] = matrix
        check_biosample_ids(sorted({b for m in matrices for b in m.columns.values()}))
        self._scratch = scratch_dir
        self._bed = bed
        self._delete = delete_matrices
        self._block_bytes = block_bytes
        self._columns: dict[str, _Columns] = {}
        self._passes: dict[str, tuple[str, _Pass]] = {}  # mark -> (ccre hash, pass)
        self._reports: dict[str, MatrixReport] = {}
        self._last_ccre: tuple[pl.DataFrame, pl.DataFrame, str] | None = None

    def biosample_marks(self) -> list[tuple[str, str]]:
        """Read from the labels only; no pass over a matrix."""
        pairs: list[tuple[str, str]] = []
        for mark, matrix in self._matrices.items():
            released = self._released(mark)
            if released is not None and not matrix.path.is_file():
                biosamples = released["biosamples"]
            else:
                biosamples = self._mapped(mark).biosamples
            pairs += [(biosample_id, mark) for biosample_id in biosamples]
        return sorted(pairs)

    def report(self, mark: str) -> MatrixReport:
        """The counts of the join; known after the pass over the matrix of ``mark``."""
        if mark in self._reports:
            return self._reports[mark]
        stored = self._released(mark) or self._done(mark)
        if stored is None:
            raise ValueError(f"the matrix of {mark!r} has not been read")
        return _report_from(stored["report"])

    def signal(self, biosample_id: str, mark: str, ccre: pl.DataFrame) -> NDArray[np.float32]:
        if mark not in self._matrices:
            raise ValueError(f"no matrix for mark {mark!r}")
        n_ccre = ccre.height
        found = self._open_pass(mark, ccre)
        if biosample_id not in found.columns:
            raise ValueError(f"the matrix of {mark!r} has no column for {biosample_id!r}")
        column = self._read_column(mark, found, found.columns[biosample_id])
        out = np.full(n_ccre, np.nan, dtype=np.float32)
        matched = found.rows >= 0
        out[found.rows[matched]] = column[matched]
        return out

    def release(self, mark: str) -> None:
        """Remove the scratch files of ``mark`` once all its outputs are written."""
        matrix = self._matrices[mark]
        done = self._done(mark)
        if done is not None:
            # What a later run needs to know when the matrix is gone.
            record = {
                "columns": dict(matrix.columns),
                "biosamples": done["biosamples"],
                "report": done["report"],
            }
            self._write_json(self._path(mark, "released.json"), record)
        for suffix in ("done.json", "values.f32", "rows.npy"):
            self._path(mark, suffix).unlink(missing_ok=True)
        self._passes.pop(mark, None)
        if self._delete and matrix.path.is_file() and self._released(mark) is not None:
            matrix.path.unlink()
            _LOG.info("deleted the matrix file of %s", mark)

    # Internal.

    def _path(self, mark: str, suffix: str) -> Path:
        return self._scratch / f"{mark}.{suffix}"

    def _write_json(self, path: Path, value: Mapping[str, object]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f"{path.name}.tmp")
        temporary.write_text(json.dumps(value, sort_keys=True), encoding="utf-8")
        temporary.replace(path)

    def _done(self, mark: str) -> dict[str, Any] | None:
        path = self._path(mark, "done.json")
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None

    def _released(self, mark: str) -> dict[str, Any] | None:
        path = self._path(mark, "released.json")
        if not path.is_file():
            return None
        record: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
        if record["columns"] != dict(self._matrices[mark].columns):
            return None  # another column map: the record says nothing about this build
        return record

    def _mapped(self, mark: str) -> _Columns:
        if mark not in self._columns:
            self._columns[mark] = _map_columns(self._matrices[mark])
        return self._columns[mark]

    def _table(self, ccre: pl.DataFrame) -> tuple[pl.DataFrame, str]:
        """``ccre`` in ``ccre_idx`` order and the hash of its ids, kept for the next call."""
        if self._last_ccre is None or self._last_ccre[0] is not ccre:
            table = ccre.sort("ccre_idx")
            if not np.array_equal(table["ccre_idx"].to_numpy(), np.arange(table.height)):
                raise ValueError("ccre_idx must number the rows of the cCRE table from 0")
            digest = hashlib.sha256("\n".join(table["ccre_id"]).encode()).hexdigest()
            self._last_ccre = (ccre, table, digest)
        return self._last_ccre[1], self._last_ccre[2]

    def _open_pass(self, mark: str, ccre: pl.DataFrame) -> _Pass:
        ccre, ccre_hash = self._table(ccre)
        if mark in self._passes and self._passes[mark][0] == ccre_hash:
            return self._passes[mark][1]
        matrix = self._matrices[mark]
        if not matrix.path.is_file():
            raise FileNotFoundError(f"the matrix file {matrix.path.name} of {mark!r} is not there")
        layout = matrix.layout
        inputs = [
            _stamp(matrix.path),
            _stamp(layout.keys_file),
            _stamp(layout.labels_file),
            _stamp(self._bed if layout.key_kind == "rdhs" else None),
            [layout.key_kind, layout.key_column, layout.delimiter, list(layout.missing)],
            sorted(matrix.columns.items()),
            ccre_hash,
        ]
        fingerprint = hashlib.sha256(json.dumps(inputs).encode()).hexdigest()
        done = self._done(mark)
        if done is None or done["fingerprint"] != fingerprint:
            done = self._read_matrix(mark, ccre, fingerprint)
        found = _Pass(
            rows=np.load(self._path(mark, "rows.npy")),
            blocks=tuple(done["blocks"]),
            columns={biosample_id: i for i, biosample_id in enumerate(done["biosamples"])},
            n_ccre=ccre.height,
        )
        self._passes[mark] = (ccre_hash, found)
        self._reports[mark] = _report_from(done["report"])
        return found

    def _read_column(self, mark: str, found: _Pass, column: int) -> NDArray[np.float32]:
        """A column of the value file: blocks of rows, each stored column by column."""
        out = np.empty(sum(found.blocks), dtype=np.float32)
        n_columns = len(found.columns)
        row = 0
        with self._path(mark, "values.f32").open("rb") as handle:
            for size in found.blocks:
                handle.seek((row * n_columns + column * size) * 4)
                if handle.readinto(out[row : row + size].data) != size * 4:
                    raise OSError(f"the scratch file of {mark!r} is too short")
                row += size
        return out

    def _key_index(self, mark: str, ccre: pl.DataFrame) -> dict[str, int]:
        """From the row key of the matrix to ``ccre_idx``."""
        by_id = dict(zip(ccre["ccre_id"], range(ccre.height), strict=True))
        if self._matrices[mark].layout.key_kind == "ccre":
            return by_id
        assert self._bed is not None
        bed = pl.read_csv(
            self._bed,
            separator="\t",
            has_header=False,
            comment_prefix="#",
            quote_char=None,
            infer_schema=False,
            glob=False,
        )
        if bed.width != 6:
            raise ValueError(f"{self._bed.name}: rDHS accessions need 6 columns, found {bed.width}")
        index: dict[str, int] = {}
        for rdhs, ccre_id in bed.select(bed.columns[3:5]).iter_rows():
            if ccre_id in by_id and index.setdefault(rdhs, by_id[ccre_id]) != by_id[ccre_id]:
                raise ValueError(f"{self._bed.name}: {rdhs} belongs to two cCREs")
        return index

    def _read_matrix(self, mark: str, ccre: pl.DataFrame, fingerprint: str) -> dict[str, Any]:
        """Stream the matrix into the scratch files; the done marker is written last."""
        matrix = self._matrices[mark]
        columns = self._mapped(mark)
        key_index = self._key_index(mark, ccre)
        self._scratch.mkdir(parents=True, exist_ok=True)
        for suffix in ("done.json", "released.json"):
            self._path(mark, suffix).unlink(missing_ok=True)

        _LOG.info("reading the matrix of %s: %d of its columns", mark, len(columns.positions))
        try:
            with self._path(mark, "values.f32").open("wb") as handle:
                writer = _BlockWriter(handle, len(columns.positions), self._block_bytes)
                rows = _stream_matrix(matrix, columns, key_index, writer)
                writer.flush()
        except (pa.ArrowException, ValueError) as error:
            raise ValueError(f"{matrix.path.name}: {error}") from error
        except OSError as error:
            # pyarrow reports a truncated file without an errno; a disk error has one.
            if error.errno is not None:
                raise
            raise ValueError(f"{matrix.path.name}: {error}") from error

        seen = rows[rows >= 0]
        if not seen.size:
            raise ValueError(
                f"{matrix.path.name}: no row matches the cCRE table "
                f"(key_kind {matrix.layout.key_kind!r}); check the layout"
            )
        if np.unique(seen).size != seen.size:
            raise ValueError(f"{matrix.path.name}: two rows of the matrix are the same cCRE")
        report = MatrixReport(
            mark=mark,
            matrix_rows=rows.size,
            matched_rows=seen.size,
            rows_not_in_ccre=rows.size - seen.size,
            ccre_without_row=ccre.height - seen.size,
            unmapped_columns=columns.unmapped,
            biosamples_without_column=columns.without_column,
        )
        _LOG.info("%s", report)
        np.save(self._path(mark, "rows.npy"), rows)
        done: dict[str, Any] = {
            "fingerprint": fingerprint,
            "blocks": writer.blocks,
            "biosamples": list(columns.biosamples),
            "report": dataclasses.asdict(report),
        }
        self._write_json(self._path(mark, "done.json"), done)
        return done


class _BlockWriter:
    """Collect rows of float32 values and write them in blocks, column by column."""

    def __init__(self, handle: BinaryIO, n_columns: int, block_bytes: int) -> None:
        self._handle = handle
        self._rows = max(1, block_bytes // (4 * n_columns))
        self._buffer = np.empty((n_columns, self._rows), dtype=np.float32)
        self._filled = 0
        self.blocks: list[int] = []

    def add(self, columns: Sequence[Any], size: int) -> None:
        """Append ``size`` rows, given as one Arrow array per column."""
        start = 0
        while start < size:
            take = min(size - start, self._rows - self._filled)
            for i, column in enumerate(columns):
                self._buffer[i, self._filled : self._filled + take] = column.slice(
                    start, take
                ).to_numpy(zero_copy_only=False)
            self._filled += take
            start += take
            if self._filled == self._rows:
                self.flush()

    def flush(self) -> None:
        if self._filled:
            self._buffer[:, : self._filled].tofile(self._handle)
            self.blocks.append(self._filled)
            self._filled = 0


def _stream_matrix(
    matrix: SignalMatrix, columns: _Columns, key_index: Mapping[str, int], writer: _BlockWriter
) -> NDArray[np.int64]:
    """Give the mapped columns to ``writer``; return the ``ccre_idx`` of every row, or -1."""
    layout = matrix.layout
    keys = None if layout.keys_file is None else _lines(layout.keys_file)
    names = [f"c{i}" for i in range(columns.n_fields)]
    wanted = [names[i] for i in columns.positions]
    types: dict[str, pa.DataType] = dict.fromkeys(wanted, pa.float32())
    if layout.key_column is not None:
        types[names[layout.key_column]] = pa.string()
    rows: list[NDArray[np.int64]] = [np.empty(0, dtype=np.int64)]
    n_rows = 0
    with (
        pa.input_stream(str(matrix.path)) as stream,
        csv.open_csv(
            stream,
            read_options=csv.ReadOptions(
                column_names=names, skip_rows=columns.header_lines, block_size=_BLOCK_OF_TEXT
            ),
            parse_options=csv.ParseOptions(delimiter=layout.delimiter, quote_char=False),
            convert_options=csv.ConvertOptions(
                column_types=types,
                include_columns=list(types),
                null_values=list(layout.missing),
                strings_can_be_null=False,
            ),
        ) as reader,
    ):
        for batch in reader:
            size = batch.num_rows
            if layout.key_column is not None:
                batch_keys = batch.column(names[layout.key_column]).to_pylist()
            else:
                assert keys is not None
                batch_keys = keys[n_rows : n_rows + size]
                if len(batch_keys) != size:
                    raise ValueError("the keys file has fewer lines than the matrix has rows")
            found = (key_index.get(key, -1) for key in batch_keys)
            rows.append(np.fromiter(found, np.int64, count=size))
            n_rows += size
            writer.add([batch.column(name) for name in wanted], size)
    if keys is not None and len(keys) != n_rows:
        raise ValueError(f"{n_rows} rows but {len(keys)} lines in the keys file")
    return np.concatenate(rows)


def _report_from(stored: Mapping[str, Any]) -> MatrixReport:
    fields: dict[str, Any] = dict(stored)
    fields["biosamples_without_column"] = tuple(stored["biosamples_without_column"])
    return MatrixReport(**fields)


def _map_columns(matrix: SignalMatrix) -> _Columns:
    """Find the columns of the column map among the labels of the matrix."""
    layout = matrix.layout
    name = matrix.path.name
    header_lines = 0 if layout.labels_file else 1
    first = _lines(matrix.path, header_lines + 1)
    if len(first) <= header_lines:
        raise ValueError(f"{name}: the matrix has no data row")
    n_fields = len(first[-1].split(layout.delimiter))
    key = layout.key_column
    if key is not None and key >= n_fields:
        raise ValueError(f"{name}: key_column {key} but a row has {n_fields} fields")
    value_fields = [i for i in range(n_fields) if i != key]
    if layout.labels_file is None:
        header = first[0].split(layout.delimiter)
        if len(header) != n_fields:
            raise ValueError(
                f"{name}: the header has {len(header)} fields and a row has {n_fields}"
            )
        labels = [header[i] for i in value_fields]
    else:
        labels = _lines(layout.labels_file)
        if len(labels) != len(value_fields):
            raise ValueError(f"{name}: {len(labels)} labels for {len(value_fields)} value columns")
    positions: list[int] = []
    biosamples: list[str] = []
    label_of: dict[str, str] = {}
    for field, label in zip(value_fields, labels, strict=True):
        biosample_id = matrix.columns.get(label)
        if biosample_id is None:
            continue
        if biosample_id in label_of:
            raise ValueError(
                f"{name}: columns {label_of[biosample_id]!r} and {label!r} both map to "
                f"{biosample_id!r} for {matrix.mark!r}; keep one in the column map"
            )
        label_of[biosample_id] = label
        positions.append(field)
        biosamples.append(biosample_id)
    if not positions:
        raise ValueError(f"{name}: no column label is in the column map")
    return _Columns(
        n_fields=n_fields,
        header_lines=header_lines,
        positions=tuple(positions),
        biosamples=tuple(biosamples),
        unmapped=len(labels) - len(positions),
        without_column=tuple(sorted(set(matrix.columns.values()) - set(biosamples))),
    )


def rank_quantile_u8(values: NDArray[np.float32]) -> NDArray[np.uint8]:
    """255 times the rank of each value among the finite ones, from 0 to 1.

    Ties get their average rank and the rounding is half to even. A value that is
    not finite gives 0, and so does every value when fewer than two are finite.
    """
    out = np.zeros(len(values), dtype=np.uint8)
    finite = np.isfinite(values)
    n_finite = int(finite.sum())
    if n_finite > 1:
        rank = rankdata(values[finite], method="average") - 1.0
        out[finite] = np.rint(255.0 * rank / (n_finite - 1)).astype(np.uint8)
    return out


def _signal_path(signal_dir: Path, mark: str, biosample_id: str) -> Path:
    return signal_dir / mark / f"{biosample_id}.u8.zst"


def build_biosample_signals(src: SignalSource, ccre: pl.DataFrame, out_dir: Path) -> int:
    """Write the missing files of ``out_dir/ccre_signal`` and return how many.

    A file is written under a temporary name and then renamed; a file that is there
    is kept as it is. When every file of a mark is there, a source with a
    ``release(mark)`` method is told so.
    """
    signal_dir = out_dir / "ccre_signal"
    pairs = sorted(set(src.biosample_marks()))
    check_biosample_ids(sorted({biosample_id for biosample_id, _ in pairs}))
    unknown = {mark for _, mark in pairs} - set(BUILT_MARKS)
    if unknown:
        raise ValueError(f"marks that are not built: {', '.join(sorted(unknown))}")
    compressor = zstandard.ZstdCompressor(level=_ZSTD_LEVEL)
    made = 0
    for mark in sorted({mark for _, mark in pairs}):
        for biosample_id in [b for b, m in pairs if m == mark]:
            path = _signal_path(signal_dir, mark, biosample_id)
            if path.is_file():
                continue
            values = src.signal(biosample_id, mark, ccre)
            if values.shape != (ccre.height,):
                raise ValueError(
                    f"{biosample_id} {mark}: {values.size} values for {ccre.height} cCREs"
                )
            n_missing = int((~np.isfinite(values)).sum())
            _LOG.info("%s %s: %d missing values", biosample_id, mark, n_missing)
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_name(f"{path.name}.tmp")
            temporary.write_bytes(compressor.compress(rank_quantile_u8(values).tobytes()))
            temporary.replace(path)
            made += 1
        if isinstance(src, _Releasable):
            src.release(mark)
    return made


def _read_signal(signal_dir: Path, mark: str, biosample_id: str, n_ccre: int) -> NDArray[np.uint8]:
    path = _signal_path(signal_dir, mark, biosample_id)
    data = zstandard.ZstdDecompressor().decompress(path.read_bytes())
    if len(data) != n_ccre:
        raise ValueError(f"{mark}/{path.name}: {len(data)} values for {n_ccre} cCREs")
    return np.frombuffer(data, dtype=np.uint8)


def _nullable(values: NDArray[Any], present: NDArray[np.bool_]) -> pl.Series:
    series = pl.Series(values.astype(np.uint8), dtype=pl.UInt8)
    if present.all():
        return series
    return series.set(pl.Series(~present), None)


def build_group_signal(signal_dir: Path, biosamples: pl.DataFrame, n_ccre: int) -> pl.DataFrame:
    """The table ``ccre_group_signal``, sorted by group and ``ccre_idx``.

    A group value is the rounded mean over the biosamples of the group that have
    the mark, null when none has it. The group ``all`` is the maximum over the
    groups. ``signal_dir`` is the ``ccre_signal`` directory. One group is read at
    a time.
    """
    check_biosample_ids(biosamples["biosample_id"])
    groups = sorted(biosamples["group"].unique().to_list())
    if "all" in groups:
        raise ValueError("'all' is the name of the maximum over the groups")
    maximum = np.zeros((len(MARKS), n_ccre), dtype=np.uint8)
    in_any = [False] * len(MARKS)
    ccre_idx = pl.Series("ccre_idx", np.arange(n_ccre, dtype=np.uint32))

    def table(group: str, columns: list[pl.Series]) -> pl.DataFrame:
        return pl.DataFrame(
            [ccre_idx, pl.repeat(group, n_ccre, dtype=pl.String, eager=True).alias("group")]
            + [column.alias(f"q_{mark}") for mark, column in zip(MARKS, columns, strict=True)]
        )

    null_column = pl.repeat(None, n_ccre, dtype=pl.UInt8, eager=True)
    frames: dict[str, pl.DataFrame] = {}
    for group in groups:
        members = biosamples.filter(pl.col("group") == group).sort("biosample_id")
        columns: list[pl.Series] = []
        for number, mark in enumerate(MARKS):
            ids = members.filter(pl.col(f"has_{mark}"))["biosample_id"].to_list()
            if not ids:
                columns.append(null_column)
                continue
            total = np.zeros(n_ccre, dtype=np.uint32)
            for biosample_id in ids:
                total += _read_signal(signal_dir, mark, biosample_id, n_ccre)
            mean = np.rint(total / len(ids)).astype(np.uint8)
            np.maximum(maximum[number], mean, out=maximum[number])
            in_any[number] = True
            columns.append(pl.Series(mean, dtype=pl.UInt8))
        frames[group] = table(group, columns)
    frames["all"] = table(
        "all",
        [
            pl.Series(maximum[i], dtype=pl.UInt8) if in_any[i] else null_column
            for i in range(len(MARKS))
        ],
    )
    return pl.concat([frames[group] for group in sorted(frames)])


def build_top_biosamples(
    signal_dir: Path, biosamples: pl.DataFrame, n_ccre: int, k: int = 3
) -> pl.DataFrame:
    """The table ``ccre_top_biosamples``, sorted by ``ccre_idx`` and rank.

    The score of a biosample is the larger of its access and H3K27ac values; a
    biosample with neither mark is not ranked and ties go to the lower
    ``biosample_idx``. Memory is proportional to ``n_ccre * k``.
    """
    if not 1 <= k <= 255:
        raise ValueError("k must be from 1 to 255")
    check_biosample_ids(biosamples["biosample_id"])
    marks = ("access", "h3k27ac")
    # -1: no biosample in this place, and no value of the mark.
    score = np.full((k, n_ccre), -1, dtype=np.int16)
    who = np.zeros((k, n_ccre), dtype=np.uint16)
    kept = np.full((len(marks), k, n_ccre), -1, dtype=np.int16)
    for sample in biosamples.sort("biosample_idx").iter_rows(named=True):
        values = [
            _read_signal(signal_dir, mark, sample["biosample_id"], n_ccre).astype(np.int16)
            if sample[f"has_{mark}"]
            else None
            for mark in marks
        ]
        available = [v for v in values if v is not None]
        if not available:
            continue
        new = np.maximum.reduce(available)
        # Places held by an earlier biosample with at least this score stay ahead.
        place = (score >= new).sum(axis=0)
        for level in range(k - 1, -1, -1):
            lower = place < level  # the entry above moves down into this level
            here = place == level
            for array, value in (
                (score, new),
                (who, np.uint16(sample["biosample_idx"])),
                (kept[0], -1 if values[0] is None else values[0]),
                (kept[1], -1 if values[1] is None else values[1]),
            ):
                if level:
                    np.copyto(array[level], array[level - 1], where=lower)
                np.copyto(array[level], value, where=here)
    filled = score.T.ravel() >= 0
    columns = {
        "ccre_idx": np.repeat(np.arange(n_ccre, dtype=np.uint32), k)[filled],
        "rank": np.tile(np.arange(1, k + 1, dtype=np.uint8), n_ccre)[filled],
        "biosample_idx": who.T.ravel()[filled],
    }
    out = pl.DataFrame(columns)
    for number, mark in enumerate(marks):
        flat = kept[number].T.ravel()[filled]
        out = out.with_columns(_nullable(np.maximum(flat, 0), flat >= 0).alias(f"q_{mark}"))
    return out
