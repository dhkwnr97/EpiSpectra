"""The enhancer-gene link files of the bundle from ENCODE-rE2G thresholded predictions.

Each input is tab-separated text, plain or gzip-compressed, with one header line. Lines
before it that start with ``#`` and hold no tab are comments, and a ``#`` in front of
the header is ignored. The output is ``<out_dir>/<chrom>.parquet``, with the columns of
``E2G_SCHEMA`` and rows in the order of start, end, gene_id, biosample_idx and score.

Only polars and the standard library are used, so that the conversion also runs on
Windows.
"""

import gzip
import logging
import re
import tempfile
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import polars as pl

from epispectra.bundle.reader import E2G_SCHEMA

_LOG = logging.getLogger(__name__)
_CHROMS = (*(f"chr{number}" for number in range(1, 23)), "chrX", "chrY", "chrM")
_MISSING = ["", "NA", "NaN", "nan"]
# The stem of a link file, ``<chrom>.parquet``.
LINK_FILE_STEM = re.compile(r"chr([0-9]+|X|Y|M)")
_DROP_REASONS = ("no_score", "below_threshold", "other_chromosome", "unknown_gene")


@dataclass(frozen=True)
class E2gLayout:
    """The header names of the columns that are read from a prediction file.

    The defaults are NOT CONFIRMED: no ENCODE file has been opened. They follow the
    column names of the ENCODE-rE2G pipeline and the column positions that the IGVF
    catalog adapter reads (chromosome, start, end first; the Ensembl gene id seventh;
    the score last).
    """

    chrom: str = "chr"
    start: str = "start"
    end: str = "end"
    gene_id: str = "TargetGeneEnsemblID"
    score: str = "Score"


@dataclass(frozen=True)
class E2gReport:
    """What a build wrote, and how many input rows it left out, by reason."""

    rows: dict[str, int]  # chromosome -> rows written
    dropped: dict[str, int]  # reason -> rows
    n_files: int


def _header(path: Path) -> tuple[list[str], int]:
    """The column names and the number of lines up to and including the header."""
    with path.open("rb") as handle:
        compressed = handle.read(2) == b"\x1f\x8b"
    opener = gzip.open if compressed else open
    with opener(path, "rt", encoding="utf-8-sig") as handle:
        for number, line in enumerate(handle, start=1):
            if not line.strip() or (line.startswith("#") and "\t" not in line):
                continue
            names = [name.strip() for name in line.rstrip("\r\n").split("\t")]
            names[0] = names[0].lstrip("#").strip()
            return names, number
    raise ValueError(f"{path.name}: no header line")


def _read(path: Path, layout: E2gLayout) -> pl.DataFrame:
    """The columns ``chrom``, ``start``, ``end``, ``gene_id`` and ``score`` of one file."""
    wanted = {
        "chrom": layout.chrom,
        "start": layout.start,
        "end": layout.end,
        "gene_id": layout.gene_id,
        "score": layout.score,
    }
    try:
        names, header_lines = _header(path)
        absent = [name for name in wanted.values() if name not in names]
        if absent:
            raise ValueError(
                f"{path.name}: no column {', '.join(map(repr, absent))}; "
                f"the header has {', '.join(names)}"
            )
        table = pl.read_csv(
            path,
            separator="\t",
            has_header=False,
            skip_rows=header_lines,
            schema={f"c{i}": pl.String for i in range(len(names))},
            quote_char=None,
            null_values=_MISSING,
            raise_if_empty=False,
            glob=False,
        )
        table = table.select(
            pl.col(f"c{names.index(name)}").alias(key) for key, name in wanted.items()
        ).with_columns(
            pl.col("start").cast(pl.Int64),
            pl.col("end").cast(pl.Int64),
            pl.col("score").cast(pl.Float64),
        )
    except (OSError, EOFError, UnicodeError, pl.exceptions.PolarsError) as error:
        reason = type(error).__name__  # the message may hold the full path
        raise ValueError(f"{path.name}: cannot read ({reason})") from error
    invalid = table.filter(
        pl.col("start").is_null() | pl.col("end").is_null() | (pl.col("end") <= pl.col("start"))
    )
    if invalid.height:
        raise ValueError(f"{path.name}: a row does not hold an interval with start < end")
    return table


def _select(
    table: pl.DataFrame, threshold: float, genes: pl.Series, dropped: dict[str, int]
) -> pl.DataFrame:
    """The rows to keep; the others are counted in ``dropped``."""
    table = table.with_columns(pl.col("gene_id").str.replace(r"\.[0-9]+$", ""))
    keep = {
        "no_score": pl.col("score").is_not_null(),
        "below_threshold": pl.col("score") >= threshold,
        "other_chromosome": pl.col("chrom").is_in(list(_CHROMS)).fill_null(False),
        "unknown_gene": pl.col("gene_id").is_in(genes.implode()).fill_null(False),
    }
    for reason in _DROP_REASONS:
        before = table.height
        table = table.filter(keep[reason])
        dropped[reason] += before - table.height
    return table


def build_e2g_report(
    predictions: Iterable[tuple[str, Path]],
    biosamples: pl.DataFrame,
    genes: pl.DataFrame,
    threshold: float,
    out_dir: Path,
    *,
    layout: E2gLayout | None = None,
) -> E2gReport:
    """``build_e2g`` that also says how many rows were dropped.

    One input file is held in memory at a time, and then one output chromosome.
    Link files of an earlier build in ``out_dir`` are replaced; those of a chromosome
    without rows in this build are removed.
    """
    layout = layout or E2gLayout()
    index = dict(biosamples.select("biosample_id", "biosample_idx").iter_rows())
    inputs = list(predictions)
    unknown = sorted({biosample_id for biosample_id, _ in inputs} - set(index))
    if unknown:
        raise ValueError(f"not in biosamples: biosample_id {', '.join(map(repr, unknown))}")

    gene_ids = genes["gene_id"]
    dropped: dict[str, int] = dict.fromkeys(_DROP_REASONS, 0)
    parts: dict[str, list[Path]] = {}
    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".e2g-", dir=out_dir) as scratch:
        scratch_dir = Path(scratch)
        for number, (biosample_id, path) in enumerate(inputs):
            table = _select(_read(path, layout), threshold, gene_ids, dropped).with_columns(
                biosample_idx=pl.lit(index[biosample_id])
            )
            for (chrom,), rows in table.partition_by("chrom", as_dict=True).items():
                part = scratch_dir / f"{chrom}.{number}.parquet"
                rows.select(
                    pl.col(name).cast(dtype) for name, dtype in E2G_SCHEMA.items()
                ).write_parquet(part)
                parts.setdefault(str(chrom), []).append(part)
        _LOG.info("rE2G: %d files, dropped rows by reason: %s", len(inputs), dropped)
        if not parts:
            raise ValueError(
                f"no link is left of {len(inputs)} prediction files; dropped rows: {dropped}"
            )

        counts: dict[str, int] = {}
        written: dict[str, Path] = {}
        for chrom in (chrom for chrom in _CHROMS if chrom in parts):
            # Every column is a sort key, so that ties cannot differ between two runs.
            table = (
                pl.scan_parquet(parts[chrom], glob=False)
                .collect()
                .sort("start", "end", "gene_id", "biosample_idx", "score")
                .rechunk()
            )
            written[chrom] = scratch_dir / f"{chrom}.parquet"
            table.write_parquet(written[chrom])
            counts[chrom] = table.height
        # Only now, when every chromosome is written, is out_dir changed.
        for chrom, path in written.items():
            path.replace(out_dir / f"{chrom}.parquet")
    for old in out_dir.glob("*.parquet"):
        if LINK_FILE_STEM.fullmatch(old.stem) and old.stem not in counts:
            old.unlink()
    return E2gReport(rows=counts, dropped=dropped, n_files=len(inputs))


def build_e2g(
    predictions: Iterable[tuple[str, Path]],
    biosamples: pl.DataFrame,
    genes: pl.DataFrame,
    threshold: float,
    out_dir: Path,
    *,
    layout: E2gLayout | None = None,
) -> dict[str, int]:
    """Write one link file per chromosome into ``out_dir`` and return its row counts.

    ``predictions`` holds ``(biosample_id, file)`` pairs. Rows with a score of at least
    ``threshold`` are kept whose gene is in ``genes``; a version suffix of the gene id
    is ignored. A ``biosample_id`` that ``biosamples`` lacks, a file without one of the
    columns of ``layout`` and a build without any link are a ``ValueError``.
    """
    return build_e2g_report(predictions, biosamples, genes, threshold, out_dir, layout=layout).rows
