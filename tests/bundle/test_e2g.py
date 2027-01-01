# The test bodies from the task brief are kept verbatim and leave parameters unannotated.
# pyright: reportMissingParameterType=false, reportUnknownParameterType=false
# pyright: reportOperatorIssue=false
"""Tests of the enhancer-gene link files of the bundle."""

import gzip
from collections.abc import Sequence
from pathlib import Path

import polars as pl
import pytest

from epispectra.bundle.reader import E2G_SCHEMA
from epispectra.bundle_build import e2g as e2g_module
from epispectra.bundle_build.e2g import E2gLayout, build_e2g, build_e2g_report

BIOSAMPLES = pl.DataFrame(
    {"biosample_id": ["BS_A", "BS_B"], "biosample_idx": [0, 1]},
    schema={"biosample_id": pl.String, "biosample_idx": pl.UInt16},
)
GENES = pl.DataFrame({"gene_id": ["ENSG01", "ENSG02"]})
_HEADER = ("#chr", "start", "end", "name", "TargetGeneEnsemblID", "Score")


def _write(path: Path, rows: Sequence[tuple[object, ...]], header: Sequence[str] = _HEADER) -> Path:
    text = "".join("\t".join(map(str, row)) + "\n" for row in [tuple(header), *rows])
    if path.suffix == ".gz":
        path.write_bytes(gzip.compress(text.encode()))
    else:
        path.write_text(text, encoding="utf-8")
    return path


def _row(chrom: str, start: int, gene: str, score: object) -> tuple[object, ...]:
    return (chrom, start, start + 100, "element", gene, score)


def tiny_predictions(directory: Path) -> list[tuple[str, Path]]:
    """Two files: two rows below 0.5, one unknown gene, three chr1 and one chr2 rows kept."""
    first = [
        _row("chr1", 900, "ENSG01", 0.9),
        _row("chr1", 100, "ENSG02", 0.5),
        _row("chr1", 300, "ENSG01", 0.49),
        _row("chr2", 100, "ENSG01", 0.7),
    ]
    second = [
        _row("chr1", 500, "ENSG01", 0.8),
        _row("chr1", 600, "ENSG99", 0.8),
        _row("chr2", 400, "ENSG02", 0.1),
    ]
    return [
        ("BS_A", _write(directory / "a.bed.gz", first)),
        ("BS_B", _write(directory / "b.bed", second)),
    ]


def test_e2g_threshold_partition_and_sort(tmp_path):
    n = build_e2g(tiny_predictions(tmp_path), BIOSAMPLES, GENES, threshold=0.5, out_dir=tmp_path / "e2g_links")
    assert n == {"chr1": 3, "chr2": 1}                               # 0.5 미만 2행과 모르는 gene 1행이 빠진다
    c1 = pl.read_parquet(tmp_path / "e2g_links" / "chr1.parquet")
    assert c1.columns == ["start", "end", "gene_id", "biosample_idx", "score"] and c1["start"].is_sorted() and c1["score"].min() >= 0.5


def test_columns_types_and_dropped_counts(tmp_path: Path) -> None:
    out = tmp_path / "out"
    report = build_e2g_report(tiny_predictions(tmp_path), BIOSAMPLES, GENES, 0.5, out)
    assert report.n_files == 2
    assert report.dropped == {
        "no_score": 0,
        "below_threshold": 2,
        "other_chromosome": 0,
        "unknown_gene": 1,
    }
    assert dict(pl.read_parquet(out / "chr1.parquet").schema) == E2G_SCHEMA
    assert sorted(p.name for p in out.iterdir()) == ["chr1.parquet", "chr2.parquet"]


def test_missing_score_gene_and_other_chromosome_are_counted(tmp_path: Path) -> None:
    rows = [
        _row("chr1", 100, "ENSG01", "NA"),
        _row("chr1", 200, "NA", 0.9),
        _row("chrUn_1", 300, "ENSG01", 0.9),
        _row("chrX", 400, "ENSG01", 0.9),
    ]
    predictions = [("BS_A", _write(tmp_path / "a.tsv", rows))]
    report = build_e2g_report(predictions, BIOSAMPLES, GENES, 0.5, tmp_path / "out")
    assert report.rows == {"chrX": 1}
    assert report.dropped == {
        "no_score": 1,
        "below_threshold": 0,
        "other_chromosome": 1,
        "unknown_gene": 1,
    }


def test_version_suffix_of_a_gene_id_is_ignored(tmp_path: Path) -> None:
    predictions = [("BS_A", _write(tmp_path / "a.tsv", [_row("chr1", 100, "ENSG01.17", 0.9)]))]
    assert build_e2g(predictions, BIOSAMPLES, GENES, 0.5, tmp_path / "out") == {"chr1": 1}
    assert pl.read_parquet(tmp_path / "out" / "chr1.parquet")["gene_id"].to_list() == ["ENSG01"]


def test_layout_names_the_columns_and_comments_are_skipped(tmp_path: Path) -> None:
    path = tmp_path / "a.tsv"
    path.write_text(
        "# a comment without a tab\nc\ts\te\tg\tv\nchr1\t1\t9\tENSG01\t0.9\n", encoding="utf-8"
    )
    layout = E2gLayout(chrom="c", start="s", end="e", gene_id="g", score="v")
    counts = build_e2g([("BS_A", path)], BIOSAMPLES, GENES, 0.5, tmp_path / "out", layout=layout)
    assert counts == {"chr1": 1}


def test_absent_column_names_the_file(tmp_path: Path) -> None:
    path = _write(tmp_path / "odd.bed.gz", [], header=("#chr", "start", "end", "Score"))
    with pytest.raises(ValueError, match=r"odd\.bed\.gz: no column 'TargetGeneEnsemblID'") as info:
        build_e2g([("BS_A", path)], BIOSAMPLES, GENES, 0.5, tmp_path / "out")
    assert str(tmp_path) not in str(info.value)


@pytest.mark.parametrize(
    "content", [b"", b"\x1f\x8bnot gzip", b"#chr\tstart\tend\tTargetGeneEnsemblID\tScore\nchr1\tx\t9\tENSG01\t1\n"]
)
def test_broken_file_is_named(tmp_path: Path, content: bytes) -> None:
    path = tmp_path / "broken.bed"
    path.write_bytes(content)
    with pytest.raises(ValueError, match=r"broken\.bed"):
        build_e2g([("BS_A", path)], BIOSAMPLES, GENES, 0.5, tmp_path / "out")


def test_unknown_biosample_is_named(tmp_path: Path) -> None:
    predictions = [("BS_Z", tmp_path / "never_read")]
    with pytest.raises(ValueError, match="BS_Z"):
        build_e2g(predictions, BIOSAMPLES, GENES, 0.5, tmp_path / "out")


def test_no_link_at_all_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="no link"):
        build_e2g(tiny_predictions(tmp_path), BIOSAMPLES, GENES, 0.99, tmp_path / "out")
    assert list((tmp_path / "out").iterdir()) == []


def test_two_builds_give_the_same_files_whatever_the_input_order(tmp_path: Path) -> None:
    predictions = tiny_predictions(tmp_path)
    build_e2g(predictions, BIOSAMPLES, GENES, 0.5, tmp_path / "one")
    build_e2g(predictions[::-1], BIOSAMPLES, GENES, 0.5, tmp_path / "two")
    for name in ("chr1.parquet", "chr2.parquet"):
        assert (tmp_path / "one" / name).read_bytes() == (tmp_path / "two" / name).read_bytes()


def test_a_rebuild_removes_the_files_of_chromosomes_without_rows(tmp_path: Path) -> None:
    out = tmp_path / "out"
    predictions = tiny_predictions(tmp_path)
    build_e2g(predictions, BIOSAMPLES, GENES, 0.5, out)
    assert build_e2g(predictions, BIOSAMPLES, GENES, 0.75, out) == {"chr1": 2}
    assert [p.name for p in out.iterdir()] == ["chr1.parquet"]


def test_inputs_are_read_one_at_a_time(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Every file is turned into part files before the next one is read."""
    predictions = [
        ("BS_A", _write(tmp_path / f"{i}.tsv", [_row("chr1", 1000 - i, "ENSG01", 0.9)]))
        for i in range(12)
    ]
    out = tmp_path / "out"
    parts_before_read: list[int] = []
    real = e2g_module._read  # pyright: ignore[reportPrivateUsage]

    def read(path: Path, layout: E2gLayout) -> pl.DataFrame:
        parts_before_read.append(len(list(out.rglob("*.parquet"))))
        return real(path, layout)

    monkeypatch.setattr(e2g_module, "_read", read)
    assert build_e2g(predictions, BIOSAMPLES, GENES, 0.5, out) == {"chr1": 12}
    assert parts_before_read == list(range(12))
    assert pl.read_parquet(out / "chr1.parquet")["start"].is_sorted()
