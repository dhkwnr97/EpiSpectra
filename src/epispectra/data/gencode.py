"""GENCODE GFF3 parser → gene/transcript/exon table.

GENCODE v45 GFF3 is the authoritative gene annotation for the project
(`docs/v2_03 §7.5`). The user downloads `gencode.v45.annotation.gff3.gz`
manually and places it under `epispectra_data/raw/annotation/gencode/v45/`.
"""

from __future__ import annotations

import gzip
import io
from pathlib import Path
from typing import IO

import polars as pl

from epispectra.util.logging import get_logger

_LOG = get_logger(__name__)


def _open_text(path: Path) -> IO[str]:
    r"""Open a gff3 or gff3.gz file as text."""
    if path.suffix == ".gz":
        return io.TextIOWrapper(gzip.open(path, "rb"), encoding="utf-8")
    return path.open("r", encoding="utf-8")


def _parse_attributes(attr_field: str) -> dict[str, str]:
    r"""GFF3 attribute column is `;`-separated `key=value` pairs."""
    out: dict[str, str] = {}
    for token in attr_field.split(";"):
        token_stripped = token.strip()
        if not token_stripped or "=" not in token_stripped:
            continue
        k, _, v = token_stripped.partition("=")
        out[k] = v
    return out


def load_gencode_v45(
    gff3_gz_path: Path,
    feature_whitelist: tuple[str, ...] = ("gene", "transcript", "exon"),
) -> pl.DataFrame:
    r"""Parse GENCODE GFF3 into a Polars DataFrame.

    Parameters
    ----------
    gff3_gz_path:
        Path to `gencode.v{N}.annotation.gff3` or `.gff3.gz`.
    feature_whitelist:
        Feature types (column 3 of GFF3) to retain.

    Returns
    -------
    pl.DataFrame
        Columns: `feature`, `chromosome`, `start`, `end`, `strand`, `gene_id`,
        `gene_name`, `gene_type`, `transcript_id`, `transcript_type`.

    Notes
    -----
    GFF3 is **1-based, inclusive** on both `start` and `end`. We preserve that
    convention here (do NOT convert to 0-based) so the values match
    `chrN:start-end` query strings the rest of the pipeline uses.
    """
    if not gff3_gz_path.exists():
        raise FileNotFoundError(f"GENCODE GFF3 not found: {gff3_gz_path}")

    _LOG.info("Parsing GENCODE GFF3: %s", gff3_gz_path)
    rows: list[dict[str, object]] = []
    allowed = set(feature_whitelist)

    with _open_text(gff3_gz_path) as fh:
        for line in fh:
            if not line or line.startswith("#"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 9:
                continue
            feature = parts[2]
            if feature not in allowed:
                continue
            attrs = _parse_attributes(parts[8])
            rows.append({
                "feature": feature,
                "chromosome": parts[0],
                "start": int(parts[3]),
                "end": int(parts[4]),
                "strand": parts[6],
                "gene_id": attrs.get("gene_id"),
                "gene_name": attrs.get("gene_name"),
                "gene_type": attrs.get("gene_type"),
                "transcript_id": attrs.get("transcript_id"),
                "transcript_type": attrs.get("transcript_type"),
            })

    _LOG.info("GENCODE: %d records retained", len(rows))
    return pl.DataFrame(
        rows,
        schema={
            "feature": pl.String,
            "chromosome": pl.String,
            "start": pl.Int64,
            "end": pl.Int64,
            "strand": pl.String,
            "gene_id": pl.String,
            "gene_name": pl.String,
            "gene_type": pl.String,
            "transcript_id": pl.String,
            "transcript_type": pl.String,
        },
    )
