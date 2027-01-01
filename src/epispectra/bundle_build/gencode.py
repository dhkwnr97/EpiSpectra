"""Gene tables of the bundle from a GENCODE GTF file, plain or gzip-compressed.

``genes`` has every gene. ``tss``, ``exons`` and ``splice_sites`` come from the
transcripts of protein-coding genes that carry the tag ``basic``; later stages rely
on that. Intervals are 0-based and half-open, ``pos`` is 1-based, and gene ids have
no version suffix. The ``_PAR_Y`` copies of genes are left out.
"""

from pathlib import Path

import polars as pl

_COLUMNS = (
    "chrom",
    "source",
    "feature",
    "start",
    "end",
    "score",
    "strand",
    "frame",
    "attributes",
)
_PAR_Y = "_PAR_Y"


def _attribute(key: str) -> pl.Expr:
    return pl.col("attributes").str.extract(rf'(?:^|;)\s*{key} "([^"]*)"', 1)


def _read(gtf: Path) -> pl.DataFrame:
    """The gene, transcript, exon and CDS lines, with 0-based ``start``."""
    return (
        pl.scan_csv(
            gtf,
            separator="\t",
            has_header=False,
            comment_prefix="#",
            quote_char=None,
            schema={name: pl.String for name in _COLUMNS},
            glob=False,
        )
        .filter(pl.col("feature").is_in(["gene", "transcript", "exon", "CDS"]))
        .select(
            "chrom",
            "feature",
            pl.col("start").cast(pl.Int64) - 1,
            pl.col("end").cast(pl.Int64),
            "strand",
            gene_id=_attribute("gene_id"),
            gene_symbol=_attribute("gene_name"),
            gene_type=_attribute("gene_type"),
            transcript_id=_attribute("transcript_id"),
            basic=pl.col("attributes").str.contains(r'(?:^|;)\s*tag "basic"'),
        )
        .collect()
    )


def _genes(rows: pl.DataFrame) -> pl.DataFrame:
    genes = rows.filter(pl.col("feature") == "gene")
    repeated = genes.filter(pl.col("gene_id").is_duplicated())
    if repeated.height:
        raise ValueError(f"the GTF has two gene lines for {repeated['gene_id'][0]}")
    return genes.select(
        "gene_id",
        pl.col("gene_symbol").fill_null(pl.col("gene_id")),
        "chrom",
        "start",
        "end",
        "strand",
        "gene_type",
    ).sort("chrom", "start", "end", "gene_id")


def _splice_sites(exons: pl.DataFrame) -> pl.DataFrame:
    """The first and last two bases of each intron, fewer where the intron is shorter."""
    introns = (
        exons.sort("transcript_id", "start", "end")
        .with_columns(intron_start=pl.col("end").shift(1).over("transcript_id"))
        .filter(pl.col("intron_start") < pl.col("start"))
        .select("gene_id", "chrom", "intron_start", intron_end=pl.col("start"))
    )
    donor_side = introns.select(
        "gene_id",
        "chrom",
        start="intron_start",
        end=pl.min_horizontal(pl.col("intron_start") + 2, "intron_end"),
    )
    other_side = introns.select(
        "gene_id",
        "chrom",
        start=pl.max_horizontal(pl.col("intron_end") - 2, "intron_start"),
        end="intron_end",
    )
    return pl.concat([donor_side, other_side]).unique().sort("chrom", "start", "end", "gene_id")


def build_gene_tables(gtf: Path) -> dict[str, pl.DataFrame]:
    """The tables ``genes``, ``tss``, ``exons`` and ``splice_sites`` of the bundle."""
    rows = _read(gtf)
    if rows["gene_id"].null_count():
        raise ValueError(f"{gtf.name}: a feature line has no gene_id")
    rows = rows.filter(
        ~pl.col("gene_id").str.ends_with(_PAR_Y),
        ~pl.col("transcript_id").str.ends_with(_PAR_Y).fill_null(False),
    ).with_columns(pl.col("gene_id").str.replace(r"\.[0-9]+$", ""))

    transcripts = rows.filter(
        pl.col("feature") == "transcript",
        pl.col("basic"),
        pl.col("gene_type") == "protein_coding",
    )
    five_prime = pl.when(pl.col("strand") == "+").then(pl.col("start") + 1).otherwise(pl.col("end"))
    tss = (
        transcripts.select("gene_id", "chrom", five_prime.alias("pos"), "strand")
        .unique()
        .sort("chrom", "pos", "gene_id")
    )
    parts = rows.filter(pl.col("feature").is_in(["exon", "CDS"])).join(
        transcripts.select("transcript_id"), on="transcript_id", how="semi"
    )
    exons = (
        parts.select("gene_id", "chrom", "start", "end", is_cds=pl.col("feature") == "CDS")
        .unique()
        .sort("chrom", "start", "end", "gene_id", "is_cds")
    )
    return {
        "genes": _genes(rows),
        "tss": tss,
        "exons": exons,
        "splice_sites": _splice_sites(parts.filter(pl.col("feature") == "exon")),
    }
