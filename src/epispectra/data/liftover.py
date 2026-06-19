"""hg19 → GRCh38 coordinate lift-over.

EpiSpectra works in GRCh38 throughout (`docs/v2_03 §12`). Any hg19 input must
be lifted via the UCSC `liftOver` chain file. We use the `pyliftover` library
(pure Python; no external binary needed), with the chain file placed manually
by the user under `epispectra_data/raw/annotation/ucsc_conservation/` or
similar.

Failures (chain returns no mapping, maps to a different chromosome, or splits
into multiple regions) are returned in a separate DataFrame so the caller can
log them to `manifests/liftover_failures.tsv`.

Note: `pyliftover` is a soft dependency. If not installed, this module raises
ImportError when first used. Add via `uv add pyliftover` only when the user
actually needs a liftover pass.
"""

from __future__ import annotations

from pathlib import Path

import polars as pl

from epispectra.util.logging import get_logger

_LOG = get_logger(__name__)


def liftover_hg19_to_hg38(
    df: pl.DataFrame,
    chain_path: Path,
    chrom_col: str = "chromosome",
    pos_col: str = "position",
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Lift coordinates in `df` from hg19/GRCh37 to hg38/GRCh38.

    Parameters
    ----------
    df:
        Input DataFrame with `chrom_col` (string, e.g. `"chr1"` or `"1"`) and
        `pos_col` (1-based int).
    chain_path:
        Path to `hg19ToHg38.over.chain.gz` placed by the user.
    chrom_col, pos_col:
        Column names in `df` carrying the chromosome and 1-based position.

    Returns
    -------
    lifted:
        Same schema as `df` but with `chrom_col` and `pos_col` overwritten with
        GRCh38 coordinates. Adds a `source_build` column set to `"GRCh37"`.
    failed:
        Rows that liftover dropped or remapped ambiguously, with an extra
        `liftover_reason` column.

    Notes
    -----
    pyliftover takes a 0-based query position and returns 0-based hits. We
    convert from / to the project's 1-based `position` convention internally.

    A row is moved to `failed` if:
    - pyliftover returns no hit.
    - The hit maps to a different chromosome (likely cross-chromosome rearrangement).
    - pyliftover returns multiple hits (ambiguous; we don't pick one).
    """
    try:
        from pyliftover import LiftOver  # type: ignore[import-untyped]  # noqa: PLC0415
    except ImportError as exc:
        raise ImportError(
            "liftover_hg19_to_hg38 requires `pyliftover`. Install via "
            "`uv add pyliftover` only when you actually need a hg19→hg38 pass."
        ) from exc

    if not chain_path.exists():
        raise FileNotFoundError(f"liftover chain file not found: {chain_path}")
    if chrom_col not in df.columns or pos_col not in df.columns:
        raise KeyError(
            f"input frame must contain columns {chrom_col!r} and {pos_col!r}; "
            f"got {df.columns}"
        )

    lo = LiftOver(str(chain_path))

    new_chroms: list[str | None] = []
    new_positions: list[int | None] = []
    failure_reasons: list[str | None] = []

    for chrom_in, pos_in in zip(df[chrom_col].to_list(), df[pos_col].to_list(), strict=True):
        chrom_str = chrom_in if chrom_in.startswith("chr") else f"chr{chrom_in}"
        hits = lo.convert_coordinate(chrom_str, int(pos_in) - 1)  # pyliftover is 0-based
        if not hits:
            new_chroms.append(None)
            new_positions.append(None)
            failure_reasons.append("no_mapping")
            continue
        if len(hits) > 1:
            new_chroms.append(None)
            new_positions.append(None)
            failure_reasons.append(f"multi_hit:{len(hits)}")
            continue
        new_chrom, new_pos_zero, _strand, _score = hits[0]
        if new_chrom != chrom_str:
            new_chroms.append(None)
            new_positions.append(None)
            failure_reasons.append(f"cross_chrom:{new_chrom}")
            continue
        new_chroms.append(new_chrom)
        new_positions.append(int(new_pos_zero) + 1)  # back to 1-based
        failure_reasons.append(None)

    df_with_extras = df.with_columns(
        pl.Series("_new_chrom", new_chroms, dtype=pl.String),
        pl.Series("_new_pos", new_positions, dtype=pl.Int64),
        pl.Series("_liftover_reason", failure_reasons, dtype=pl.String),
    )

    failed = df_with_extras.filter(pl.col("_liftover_reason").is_not_null()).with_columns(
        pl.col("_liftover_reason").alias("liftover_reason"),
    ).drop(["_new_chrom", "_new_pos", "_liftover_reason"])

    lifted = df_with_extras.filter(pl.col("_liftover_reason").is_null()).with_columns(
        pl.col("_new_chrom").alias(chrom_col),
        pl.col("_new_pos").alias(pos_col),
        pl.lit("GRCh37").alias("source_build"),
    ).drop(["_new_chrom", "_new_pos", "_liftover_reason"])

    _LOG.info(
        "liftover hg19→hg38: %d in, %d lifted, %d failed",
        df.height, lifted.height, failed.height,
    )
    return lifted, failed
