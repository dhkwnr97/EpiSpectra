"""The hold-out guard and the validation report."""

import logging
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import polars as pl

from epispectra.config import load_config
from epispectra.m6.notice import AG_MODIFICATION_NOTE, AG_OUTPUT_NOTICE, has_backend
from epispectra.panel.traits import HOLDOUT_CHROMS
from epispectra.schemas import atomic_path

# The record of the hold-out uses, from the repository root.
HOLDOUT_LOG = Path("design/v2/measurements/holdout_log.tsv")
REPORT_NAME = "validation_report.md"
HEADER_SECTION = "header"  # a section with the columns key and value, shown at the top
_LOG_HEADER = "date\titems\ttheta_sha256\treason"
_LOG = logging.getLogger(__name__)


def record_holdout_use(log_path: Path, which: str, theta_sha256: str, reason: str | None) -> int:
    """Write one use of chr8 and chr22 into ``log_path`` and return its number, from 1.

    Every use counts, whatever the items. From the second one on, a ``ValueError`` is
    raised, and nothing is written, unless a reason is given.
    """
    lines = log_path.read_text(encoding="utf-8").splitlines() if log_path.exists() else []
    if lines and lines[0] != _LOG_HEADER:
        raise ValueError(f"{log_path.name} is not a hold-out log: its first line is not the header")
    rows = [line for line in lines[1:] if line.strip()]
    number = len(rows) + 1
    text = " ".join((reason or "").split())  # one cell of one line
    if number > 1 and not text:
        raise ValueError(
            f"chr8 and chr22 were used {len(rows)} time(s) before: a reason is required "
            "(--reason TEXT)"
        )
    row = "\t".join((datetime.now(UTC).date().isoformat(), which, theta_sha256, text))
    content = "".join(f"{line}\n" for line in (_LOG_HEADER, *rows, row))
    with atomic_path(log_path) as temporary:
        temporary.write_bytes(content.encode("utf-8"))
    return number


class InputLoader:
    """Every validation input is read through one of these.

    The rows of ``HOLDOUT_CHROMS`` are dropped, before anything else is done with the
    input, until ``open_holdout`` has recorded their use.
    """

    def __init__(self) -> None:
        self._holdout = False

    @property
    def holdout(self) -> bool:
        return self._holdout

    def open_holdout(
        self, log_path: Path, which: str, theta_sha256: str, reason: str | None
    ) -> int:
        """Record a use of the hold-out and, if that succeeds, let its rows through."""
        number = record_holdout_use(log_path, which, theta_sha256, reason)
        self._holdout = True
        return number

    def allows(self, chrom: str) -> bool:
        """Whether data of this chromosome may be read.

        While the hold-out is closed only the listed names pass: 1 to 22 without those of
        ``HOLDOUT_CHROMS``, X, Y, M and MT, in any case, with or without ``chr``.
        """
        return self._holdout or _bare(chrom) in _OPEN

    def rows(self, table: pl.DataFrame, name: str) -> pl.DataFrame:
        """``table``, read by the caller, without the rows that may not be read.

        The chromosome is taken from ``variant_id``. The caller uses it for an input whose
        columns ``table`` cannot take as they are, and calls this before anything else.
        """
        if self._holdout:
            return table
        return _open_rows(table, pl.col("variant_id").str.extract(r"^([^:]+):"), name)

    def table(self, path: Path, columns: Sequence[str] | None = None) -> pl.DataFrame:
        """A parquet, TSV or CSV table without the rows that may not be read.

        The chromosome is taken from the column ``chrom``, else from ``variant_id``
        (``chrom:pos:ref:alt``), else from ``locus_id`` (``chrom_pos``). A table with none
        of them is refused. With ``columns`` only those are read. While the hold-out is closed a row passes only as ``allows``
        says; a numeric column of whole numbers is read as integers. The rows dropped for
        a name that is not a chromosome of the list are counted in a warning.
        """
        text_columns = {"chrom": pl.String, "variant_id": pl.String}
        if path.suffix == ".parquet":
            lazy = pl.scan_parquet(path, glob=False)
        else:
            separator = "," if ".csv" in path.suffixes else "\t"
            lazy = pl.read_csv(path, separator=separator, schema_overrides=text_columns).lazy()
        if columns is not None:
            lazy = lazy.select(columns)
        schema = lazy.collect_schema()
        present = schema.names()
        if "chrom" in present:
            chrom = pl.col("chrom")
            if schema["chrom"].is_float():
                whole = (chrom.is_finite() & (chrom == chrom.floor())).all()  # nulls aside
                if lazy.select(whole).collect().item():
                    chrom = chrom.cast(pl.Int64, strict=False)
            chrom = chrom.cast(pl.String)
        elif "variant_id" in present:
            chrom = pl.col("variant_id").str.extract(r"^([^:]+):")
        elif "locus_id" in present:
            chrom = pl.col("locus_id").str.extract(r"^([^_]+)_")
        else:
            raise ValueError(
                f"{path.name} gives no chromosome: it needs chrom, variant_id or locus_id"
            )
        if self._holdout:
            return lazy.collect()
        return _open_rows(lazy.collect(), chrom, path.name)


def _bare(chrom: str) -> str:
    return chrom.strip().lower().removeprefix("chr").lstrip("0")


_HELD_OUT = frozenset(_bare(c) for c in HOLDOUT_CHROMS)
_OPEN = frozenset({*(str(i) for i in range(1, 23)), "x", "y", "m", "mt"}) - _HELD_OUT


def is_holdout(chrom: str) -> bool:
    """Whether this is a name of a chromosome of ``HOLDOUT_CHROMS``."""
    return _bare(chrom) in _HELD_OUT


def _open_rows(table: pl.DataFrame, chrom: pl.Expr, name: str) -> pl.DataFrame:
    """The rows of chromosomes that may be read while the hold-out is closed."""
    names = table.select(chrom.alias("chrom"))["chrom"]
    keep = [value is not None and _bare(value) in _OPEN for value in names]
    odd = [
        value
        for value, kept in zip(names, keep, strict=True)
        if not kept and (value is None or not is_holdout(value))
    ]
    if odd:
        examples = ", ".join(repr(value) for value in list(dict.fromkeys(odd))[:5])
        _LOG.warning(
            "%s: %d row(s) dropped for an unrecognised chromosome name, for example %s",
            name,
            len(odd),
            examples,
        )
    return table.filter(pl.Series(keep, dtype=pl.Boolean))


def uses_backend(run_dirs: Iterable[Path]) -> bool:
    """Whether a sequence backend scored any of the runs, by their resolved configs."""
    return any(
        has_backend(load_config(run / "config.resolved.yaml").sequence.backend) for run in run_dirs
    )


@dataclass
class ItemResult:
    """What one validation item adds to the report.

    ``sections`` are tables by name, each also written as ``<name>.tsv``; the names of an
    item start with its name. ``acceptance`` maps a criterion (``A5``) to its ``verdict``
    and to whatever else says how it was reached. ``ag_output`` says that the item used
    scores of the sequence backend, so that the report carries the notice of its output.
    """

    sections: dict[str, pl.DataFrame] = field(default_factory=dict[str, pl.DataFrame])
    acceptance: dict[str, dict[str, object]] = field(default_factory=dict[str, dict[str, object]])
    ag_output: bool = False


def _cell(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    text = f"{value:.6g}" if isinstance(value, float) else str(value)
    return text.replace("|", "\\|").replace("\n", " ")


def _markdown_table(columns: list[str], rows: list[tuple[object, ...]]) -> list[str]:
    lines = [columns, ["---"] * len(columns), *([_cell(v) for v in row] for row in rows)]
    return [f"| {' | '.join(line)} |" for line in lines]


def _write_tsv(frame: pl.DataFrame, path: Path) -> None:
    with atomic_path(path) as temporary:
        frame.write_csv(temporary, separator="\t")


def write_validation_report(
    out_dir: Path,
    sections: Mapping[str, pl.DataFrame],
    acceptance: Mapping[str, dict[str, object]],
    *,
    ag_output: bool = False,
) -> Path:
    """Write ``validation_report.md``, one TSV per section and ``acceptance.tsv``.

    The section ``header`` (key, value) is the list at the top of the report. With
    ``ag_output`` the report ends with the notice of AlphaGenome output.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    if not acceptance:  # the verdicts of an earlier run must not stay beside this report
        (out_dir / "acceptance.tsv").unlink(missing_ok=True)
    lines = ["# EpiSpectra validation report", ""]
    header = sections.get(HEADER_SECTION)
    if header is not None:
        lines += [f"- {key}: {value}" for key, value in header.iter_rows()]
        lines.append("")
    if acceptance:
        summary = [
            (
                name,
                entry.get("verdict"),
                "; ".join(f"{k} = {_cell(v)}" for k, v in entry.items() if k != "verdict"),
            )
            for name, entry in acceptance.items()
        ]
        lines += ["## Acceptance", ""]
        lines += [*_markdown_table(["criterion", "verdict", "details"], summary), ""]
        long = [
            (name, key, _cell(value))
            for name, entry in acceptance.items()
            for key, value in entry.items()
        ]
        table = pl.DataFrame(long, schema=["criterion", "key", "value"], orient="row")
        _write_tsv(table, out_dir / "acceptance.tsv")
    for name, frame in sections.items():
        if name == HEADER_SECTION:
            continue
        _write_tsv(frame, out_dir / f"{name}.tsv")
        lines += [f"## {name}", "", f"File: `{name}.tsv`", ""]
        lines += [*_markdown_table(frame.columns, frame.rows()), ""]
    if ag_output:
        lines += [AG_OUTPUT_NOTICE, "", AG_MODIFICATION_NOTE, ""]
    path = out_dir / REPORT_NAME
    with atomic_path(path) as temporary:
        temporary.write_bytes("\n".join(lines).encode("utf-8"))
    return path
