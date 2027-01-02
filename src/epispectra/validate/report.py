"""The hold-out guard and the validation report."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import polars as pl

from epispectra.m6.notice import AG_MODIFICATION_NOTE, AG_OUTPUT_NOTICE
from epispectra.panel.traits import HOLDOUT_CHROMS
from epispectra.schemas import atomic_path

# The record of the hold-out uses, from the repository root.
HOLDOUT_LOG = Path("design/v2/measurements/holdout_log.tsv")
REPORT_NAME = "validation_report.md"
HEADER_SECTION = "header"  # a section with the columns key and value, shown at the top
_LOG_HEADER = "date\titems\ttheta_sha256\treason"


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
        """Whether data of this chromosome may be read; ``chr8``, ``8`` and ``CHR8`` are one."""
        bare = _bare(chrom)  # empty: unknown, so it may be one of them
        return self._holdout or (bare != "" and bare not in {_bare(c) for c in HOLDOUT_CHROMS})

    def table(self, path: Path) -> pl.DataFrame:
        """A parquet, TSV or CSV table without the rows that may not be read.

        The chromosome is taken from the column ``chrom``, else from ``variant_id``
        (``chrom:pos:ref:alt``), else from ``locus_id`` (``chrom_pos``). A table with none
        of them is refused.
        """
        text_columns = {"chrom": pl.String, "variant_id": pl.String}
        if path.suffix == ".parquet":
            lazy = pl.scan_parquet(path)
        else:
            separator = "," if ".csv" in path.suffixes else "\t"
            lazy = pl.read_csv(path, separator=separator, schema_overrides=text_columns).lazy()
        columns = lazy.collect_schema().names()
        if "chrom" in columns:
            chrom = pl.col("chrom").cast(pl.String)
        elif "variant_id" in columns:
            chrom = pl.col("variant_id").str.extract(r"^([^:]+):")
        elif "locus_id" in columns:
            chrom = pl.col("locus_id").str.extract(r"^([^_]+)_")
        else:
            raise ValueError(
                f"{path.name} gives no chromosome: it needs chrom, variant_id or locus_id"
            )
        if not self._holdout:
            bare = chrom.str.strip_chars().str.to_lowercase().str.strip_prefix("chr")
            held_out = [_bare(c) for c in HOLDOUT_CHROMS]
            # a row whose chromosome is unknown gives null here and is dropped as well
            lazy = lazy.filter(~bare.str.strip_chars_start("0").is_in(held_out))
        return lazy.collect()


def _bare(chrom: str) -> str:
    return chrom.strip().lower().removeprefix("chr").lstrip("0")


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
