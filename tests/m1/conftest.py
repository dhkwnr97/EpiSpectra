"""Helpers of the M1 tests."""

from collections.abc import Sequence

import polars as pl

from epispectra.schemas import M0_VARIANTS


def variant_frame(variants: Sequence[tuple[str, int, float]]) -> pl.DataFrame:
    """An ``M0_VARIANTS`` frame of A>C SNVs from ``(chrom, pos, z)`` tuples, in the given order."""
    se = 0.02
    rows = [
        {
            "variant_id": f"{chrom}:{pos}:A:C",
            "chrom": chrom,
            "pos": pos,
            "ref": "A",
            "alt": "C",
            "ea_is_alt": True,
            "eaf": 0.3,
            "beta": z * se,
            "se": se,
            "z": z,
            "v": se**2,
            "n": 100_000.0,
            "flags": [],
        }
        for chrom, pos, z in variants
    ]
    schema = {
        name: pl.String if name in ("variant_id", "chrom", "ref", "alt") else pl.Float64
        for name in M0_VARIANTS
    } | {"pos": pl.Int64, "ea_is_alt": pl.Boolean, "flags": pl.List(pl.String)}
    return pl.DataFrame(rows, schema=schema)
