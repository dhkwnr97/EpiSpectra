"""Summary statistics files as a sequence of tables of text fields.

A file is parsed in blocks of whole lines, so that a caller who keeps only some columns
of each table never holds the whole file. Concatenated, the tables are the table of the
whole file.
"""

import gzip
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import polars as pl

_BLOCK = 1 << 25  # bytes of text parsed at a time
# Bytes looked at a time when nothing is parsed. The C allocator may keep the memory of
# a freed block, which is to add little to the peak of a file that is then read whole.
_CHECK_BLOCK = 1 << 16
_QUOTE, _NEWLINE, _RETURN = ord('"'), ord("\n"), ord("\r")
_BOM = b"\xef\xbb\xbf"


class IrregularQuotingError(Exception):
    """A quote that neither starts nor ends a field; where lines end is then unclear."""


def is_gzip(path: Path) -> bool:
    with path.open("rb") as handle:
        return handle.read(2) == b"\x1f\x8b"


def _quotes_are_regular(block: bytes, separator: int) -> bool:
    """Whether every other quote starts a field and the ones between end a field.

    A doubled quote inside a quoted field counts as an end followed by a start.
    """
    data = np.frombuffer(block, dtype=np.uint8)
    quotes = np.flatnonzero(data == _QUOTE)
    if quotes.size % 2:
        return False
    opening, closing = quotes[::2], quotes[1::2]
    before = np.where(opening > 0, data[opening - 1], _NEWLINE)
    after = np.where(
        closing + 1 < data.size, data[np.minimum(closing + 1, data.size - 1)], _NEWLINE
    )
    return bool(
        np.isin(before, (separator, _NEWLINE, _QUOTE)).all()
        and np.isin(after, (separator, _NEWLINE, _RETURN, _QUOTE)).all()
    )


def _end_of_records(text: bytes, quoted: bool) -> int:
    """The length of the whole lines at the start of ``text``.

    With ``quoted``, a line end inside a quoted field does not count.
    """
    if not quoted or _QUOTE not in text:
        return text.rfind(b"\n") + 1
    data = np.frombuffer(text, dtype=np.uint8)
    ends = np.flatnonzero(data == _NEWLINE)
    outside = ends[np.searchsorted(np.flatnonzero(data == _QUOTE), ends) % 2 == 0]
    return int(outside[-1]) + 1 if outside.size else 0


def _blocks(path: Path, separator: str | None, size: int) -> Iterator[bytes]:
    """The text of a plain or gzip file in blocks of about ``size`` bytes that end at a line end.

    With a ``separator`` fields may be quoted: a block then ends at a record end, and
    ``IrregularQuotingError`` is raised for quotes that do not surround fields.
    """
    quoted = separator is not None

    def checked(block: bytes) -> bytes:
        if separator is not None and not _quotes_are_regular(block, ord(separator)):
            raise IrregularQuotingError
        return block

    opener = gzip.open if is_gzip(path) else open
    with opener(path, "rb") as handle:
        rest = handle.read(size).removeprefix(_BOM)
        while piece := handle.read(size):
            end = _end_of_records(rest, quoted)
            if end:
                yield checked(rest[:end])
                rest = rest[end:] + piece
            elif quoted and len(rest) > 4 * size and _QUOTE in rest:
                raise IrregularQuotingError  # no record ends: a quote is never closed
            else:
                rest += piece
        if rest:
            yield checked(rest)


def _delimited_texts(path: Path, separator: str, size: int) -> Iterator[bytes]:
    """The blocks of a delimited file, each with the line of column names in front."""
    header = b""
    for block in _blocks(path, separator, size):
        if not header:
            header = block[: block.find(b"\n") + 1 or len(block)]
            if header.count(b'"') % 2:
                raise IrregularQuotingError
            yield block
        else:
            yield header + block


def has_regular_quoting(path: Path, separator: str) -> bool:
    """Whether ``delimited_tables`` can read the file: a pass over it that parses nothing.

    Asked first, so that no tables are held when a file must be read whole after all.
    """
    try:
        for _ in _delimited_texts(path, separator, min(_BLOCK, _CHECK_BLOCK)):
            pass
    except IrregularQuotingError:
        return False
    return True


def delimited_tables(path: Path, separator: str) -> Iterator[pl.DataFrame]:
    """The tables of a file whose first line names its columns, every field as a string."""
    for text in _delimited_texts(path, separator, _BLOCK):
        yield pl.read_csv(text, separator=separator, infer_schema=False)


def whitespace_tables(path: Path) -> Iterator[pl.DataFrame]:
    """The tables of a file whose fields are separated by runs of blanks."""
    names: list[str] = []
    done = 0  # data lines of the blocks before
    empty = True
    for block in _blocks(path, None, _BLOCK):
        # One column per line first: the separator is a control character no file holds.
        frame = pl.read_csv(
            block,
            separator="\x01",
            has_header=False,
            infer_schema=False,
            quote_char=None,
            raise_if_empty=False,
        )
        empty = False
        if not frame.width:
            continue
        lines = frame.to_series().drop_nulls().str.strip_chars()
        fields = lines.filter(lines != "").str.replace_all(r"\s+", "\t")
        if not names:
            if not fields.len():
                continue
            names = [name.strip('"') for name in fields[0].split("\t")]
            fields = fields.slice(1)
        ragged = (fields.str.count_matches("\t") != len(names) - 1).arg_true()
        if ragged.len():
            raise ValueError(
                f"{path.name}: data line {done + ragged[0] + 1} does not have {len(names)} fields"
            )
        done += fields.len()
        yield (
            fields.to_frame("line")
            .select(
                pl.col("line").str.split_exact("\t", len(names) - 1).struct.rename_fields(names)
            )
            .unnest("line")
            .with_columns(pl.all().str.strip_chars('"'))
        )
    if not names:  # the errors that polars gives for a table without any line
        if empty:
            raise pl.exceptions.NoDataError("empty CSV")
        raise IndexError("index 0 is out of bounds for sequence of length 0")
