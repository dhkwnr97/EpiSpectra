"""The cCRE table of the bundle from the ENCODE cCRE BED file.

``ccre_idx`` is the row key of every signal table: it numbers the autosomal cCREs in
the order of chromosome number, start, end and ``ccre_id``.
"""

from pathlib import Path

import polars as pl

_AUTOSOMES = {f"chr{number}": number for number in range(1, 23)}


def build_ccre(bed: Path) -> pl.DataFrame:
    """The table ``ccre`` from a BED file, plain or gzip-compressed, without header.

    The columns are chromosome, start, end, accession and class, or the layout of the
    ENCODE registry with a second accession before the cCRE accession. In both the
    last two columns are the cCRE id and the class, which is kept as written.
    """
    table = pl.scan_csv(
        bed,
        separator="\t",
        has_header=False,
        comment_prefix="#",
        quote_char=None,
        infer_schema=False,
        glob=False,
    ).collect()
    if table.width not in (5, 6):
        raise ValueError(f"{bed.name}: expected 5 or 6 columns, found {table.width}")
    chrom, start, end = table.columns[:3]
    ccre_id, ccre_class = table.columns[-2:]
    table = table.select(
        ccre_id=ccre_id,
        chrom=chrom,
        start=pl.col(start).cast(pl.Int64),
        end=pl.col(end).cast(pl.Int64),
        ccre_class=ccre_class,
    )
    if sum(table.null_count().row(0)):
        raise ValueError(f"{bed.name}: a field is empty")
    if not table.filter((pl.col("start") < 0) | (pl.col("end") <= pl.col("start"))).is_empty():
        raise ValueError(f"{bed.name}: a line does not hold an interval with start < end")
    table = table.filter(pl.col("chrom").is_in(list(_AUTOSOMES)))
    repeated = table.filter(pl.col("ccre_id").is_duplicated())
    if repeated.height:
        raise ValueError(f"{bed.name}: {repeated['ccre_id'][0]} is listed twice")
    return table.sort(
        pl.col("chrom").replace_strict(_AUTOSOMES, return_dtype=pl.Int64),
        "start",
        "end",
        "ccre_id",
    ).select(
        pl.int_range(pl.len(), dtype=pl.UInt32).alias("ccre_idx"),
        "ccre_id",
        "chrom",
        "start",
        "end",
        "ccre_class",
    )
