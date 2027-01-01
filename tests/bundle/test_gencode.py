"""Gene tables from small synthetic GENCODE-style GTF files."""

import gzip
from collections.abc import Sequence
from pathlib import Path

import polars as pl
import pytest

from epispectra.bundle_build.gencode import build_gene_tables
from tests.fixtures.mini_bundle import MiniBundle


def gtf_line(chrom: str, feature: str, start: int, end: int, strand: str, attributes: str) -> str:
    return "\t".join([chrom, "HAVANA", feature, str(start), str(end), ".", strand, ".", attributes])


def gene_lines(
    gene: str,
    chrom: str,
    strand: str,
    exons: Sequence[tuple[int, int]],
    cds: Sequence[tuple[int, int]] = (),
    *,
    gene_type: str = "protein_coding",
    transcript: str = "1",
    tags: Sequence[str] = ("basic",),
    suffix: str = "",
    with_gene: bool = True,
) -> list[str]:
    gene_part = f'gene_id "{gene}.1{suffix}"; gene_type "{gene_type}"; gene_name "{gene}_name";'
    part = f'{gene_part} transcript_id "{gene}T{transcript}.2{suffix}";'
    part += "".join(f' tag "{tag}";' for tag in tags)
    low, high = min(s for s, _ in exons), max(e for _, e in exons)
    lines = [gtf_line(chrom, "gene", low, high, strand, gene_part)] if with_gene else []
    lines.append(gtf_line(chrom, "transcript", low, high, strand, part))
    for feature, intervals in (("exon", exons), ("CDS", cds)):
        lines += [gtf_line(chrom, feature, s, e, strand, part) for s, e in intervals]
    return lines


def write_gtf(path: Path, lines: Sequence[str]) -> Path:
    text = "\n".join(["##description: synthetic", *lines]) + "\n"
    data = text.encode()
    path.write_bytes(gzip.compress(data, mtime=0) if path.suffix == ".gz" else data)
    return path


def tiny_lines() -> list[str]:
    a_exons = [(1000, 1100), (2000, 2100), (3000, 3100)]
    a_cds = [(1050, 1100), (2000, 2100), (3000, 3050)]
    return [
        *gene_lines("ENSG_A", "chr1", "+", a_exons, a_cds, tags=("CCDS", "basic")),
        *gene_lines(
            "ENSG_A",
            "chr1",
            "+",
            [(900, 950), (2000, 2100)],
            transcript="2",
            tags=("not_basic",),
            with_gene=False,
        ),
        *gene_lines("ENSG_B", "chr1", "-", [(5000, 5100), (6000, 6100)]),
        *gene_lines("ENSG_C", "chr2", "+", [(10, 90), (200, 300)], gene_type="lncRNA"),
    ]


def write_tiny_gtf(tmp_path: Path) -> Path:
    return write_gtf(tmp_path / "tiny.gtf", tiny_lines())


def test_gene_tables_from_tiny_gtf(tmp_path: Path) -> None:
    # Gene A(+): exons 1000-1100, 2000-2100, 3000-3100 of the basic transcript (1-based,
    # closed). Gene B(-): exons 5000-5100, 6000-6100. Gene C: lncRNA. The second
    # transcript of gene A has no basic tag.
    t = build_gene_tables(write_tiny_gtf(tmp_path))
    assert t["genes"].height == 3 and t["genes"]["gene_id"].str.contains(r"\.").sum() == 0
    assert t["tss"].sort("pos").select("gene_id", "pos", "strand").rows() == [
        ("ENSG_A", 1000, "+"),
        ("ENSG_B", 6100, "-"),
    ]
    cds = t["exons"].filter("is_cds").sort("start").select("start", "end").rows()
    assert cds[:3] == [(1049, 1100), (1999, 2100), (2999, 3050)]
    ss = (
        t["splice_sites"]
        .filter(pl.col("gene_id") == "ENSG_A")
        .sort("start")
        .select("start", "end")
        .rows()
    )
    assert ss == [(1100, 1102), (1997, 1999), (2100, 2102), (2997, 2999)]
    assert "ENSG_C" not in set(t["tss"]["gene_id"])


def test_genes_and_exon_rows(tmp_path: Path) -> None:
    t = build_gene_tables(write_tiny_gtf(tmp_path))
    assert t["genes"].row(0) == ("ENSG_A", "ENSG_A_name", "chr1", 999, 3100, "+", "protein_coding")
    plain = t["exons"].filter(~pl.col("is_cds"), pl.col("gene_id") == "ENSG_A")
    assert plain.select("start", "end").rows() == [(999, 1100), (1999, 2100), (2999, 3100)]
    assert set(t["exons"]["gene_id"]) == {"ENSG_A", "ENSG_B"}


def test_gzip_gtf_gives_the_same_tables(tmp_path: Path) -> None:
    plain = build_gene_tables(write_tiny_gtf(tmp_path))
    packed = build_gene_tables(write_gtf(tmp_path / "tiny.gtf.gz", tiny_lines()))
    assert plain.keys() == packed.keys()
    assert all(plain[key].equals(packed[key]) for key in plain)


def test_minus_strand_three_exons(tmp_path: Path) -> None:
    # A GTF lists the exons of a minus-strand transcript from its 5' end.
    exons = [(3000, 3100), (2000, 2100), (1000, 1100)]
    t = build_gene_tables(write_gtf(tmp_path / "m.gtf", gene_lines("ENSG_M", "chr3", "-", exons)))
    assert t["splice_sites"].select("start", "end").rows() == [
        (1100, 1102),
        (1997, 1999),
        (2100, 2102),
        (2997, 2999),
    ]
    assert t["tss"].rows() == [("ENSG_M", "chr3", 3100, "-")]


def test_single_exon_and_tiny_introns(tmp_path: Path) -> None:
    lines = [
        *gene_lines("ENSG_S", "chr1", "+", [(10, 20)]),
        # Adjacent exons have no intron; an intron of 1 bp has both ends in that base.
        *gene_lines("ENSG_T", "chr1", "+", [(100, 110), (111, 120), (122, 130)]),
    ]
    t = build_gene_tables(write_gtf(tmp_path / "s.gtf", lines))
    assert t["splice_sites"].rows() == [("ENSG_T", "chr1", 120, 121)]


def test_transcripts_share_rows_once(tmp_path: Path) -> None:
    exons = [(10, 20), (40, 50)]
    lines = [
        *gene_lines("ENSG_D", "chr1", "+", exons),
        *gene_lines("ENSG_D", "chr1", "+", exons, transcript="2", with_gene=False),
    ]
    t = build_gene_tables(write_gtf(tmp_path / "d.gtf", lines))
    assert (t["tss"].height, t["exons"].height, t["splice_sites"].height) == (1, 2, 2)


def test_par_y_rows_are_dropped(tmp_path: Path) -> None:
    exons = [(10, 20), (40, 50)]
    lines = [
        *gene_lines("ENSG_P", "chrX", "+", exons, exons),
        *gene_lines("ENSG_P", "chrY", "+", exons, exons, suffix="_PAR_Y"),
    ]
    t = build_gene_tables(write_gtf(tmp_path / "p.gtf", lines))
    for table in t.values():
        assert set(table["chrom"]) == {"chrX"}
        assert set(table["gene_id"]) == {"ENSG_P"}


def test_basic_tag_must_be_exact(tmp_path: Path) -> None:
    lines = gene_lines("ENSG_N", "chr1", "+", [(10, 20)], tags=("basic_not", "not_basic"))
    t = build_gene_tables(write_gtf(tmp_path / "n.gtf", lines))
    assert t["genes"].height == 1 and t["tss"].height == 0 and t["exons"].height == 0


def test_a_row_without_gene_id_is_an_error(tmp_path: Path) -> None:
    line = gtf_line("chr1", "gene", 1, 9, "+", 'gene_name "x";')
    with pytest.raises(ValueError, match="gene_id"):
        build_gene_tables(write_gtf(tmp_path / "x.gtf", [line]))


def test_columns_and_dtypes_match_the_mini_bundle(tmp_path: Path, mini: MiniBundle) -> None:
    built = build_gene_tables(write_tiny_gtf(tmp_path))
    assert set(built) == {"genes", "tss", "exons", "splice_sites"}
    for name, table in built.items():
        assert table.schema == pl.read_parquet(mini.root / f"{name}.parquet").schema, name
