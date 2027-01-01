"""Helpers of the M1 tests."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import polars as pl
import pytest

from epispectra.config import LociConfig
from epispectra.m1.finemap import compute_bf
from epispectra.m1.loci import assign_variants, define_loci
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


@dataclass(frozen=True)
class LocusTables:
    """The tables that pass 1 and M5 read, without a run directory."""

    m0: pl.DataFrame
    loci: pl.DataFrame  # with the loci that are not kept
    bf: pl.DataFrame
    local: pl.DataFrame


def tables_from(
    variants: Sequence[tuple[str, int, float]],
    annotated: Sequence[tuple[float, int, int]],
) -> LocusTables:
    """Run the M1 functions on ``(chrom, pos, z)`` variants with W = 0.04.

    ``annotated`` holds ``ctx_active``, ``e2g_linked`` and ``coding_splice`` per variant.
    """
    m0 = variant_frame(variants)
    loci = define_loci(m0, LociConfig())
    bf = compute_bf(assign_variants(m0, loci), 0.04)
    local = pl.DataFrame(
        {
            "variant_id": m0["variant_id"],
            "ctx_active": pl.Series([row[0] for row in annotated], dtype=pl.Float64),
            "e2g_linked": pl.Series([row[1] for row in annotated], dtype=pl.UInt8),
            "coding_splice": pl.Series([row[2] for row in annotated], dtype=pl.UInt8),
        }
    )
    return LocusTables(m0, loci, bf, local.filter(pl.col("variant_id").is_in(bf["variant_id"].implode())))


def synthetic_tables(n_variants: int = 300) -> LocusTables:
    """Five kept loci with broad signals, and a stronger one in the MHC that is excluded."""
    rng = np.random.default_rng(7)
    leads = [("chr1", 6.0), ("chr2", -6.5), ("chr3", 7.0), ("chr4", 6.2), ("chr5", 8.0), ("chr6", 12.0)]
    variants: list[tuple[str, int, float]] = []
    for chrom, peak in leads:
        first = 30_000_000 if chrom == "chr6" else 1_000_000
        distance = np.abs(np.arange(n_variants) - n_variants // 2)
        z = peak * np.exp(-distance / 150) + rng.normal(0, 0.3, n_variants)
        variants += [(chrom, first + 1000 * i, float(value)) for i, value in enumerate(z)]
    total = len(variants)
    annotated = [
        (float(q) if q > 0.6 else 0.0, int(link), int(coding))
        for q, link, coding in zip(
            rng.random(total), rng.random(total) < 0.1, rng.random(total) < 0.02, strict=True
        )
    ]
    return tables_from(variants, annotated)


@pytest.fixture(scope="session")
def tables() -> LocusTables:
    return synthetic_tables()


@pytest.fixture
def bf(tables: LocusTables) -> pl.DataFrame:
    return tables.bf


@pytest.fixture
def local(tables: LocusTables) -> pl.DataFrame:
    return tables.local


@pytest.fixture
def loci(tables: LocusTables) -> pl.DataFrame:
    return tables.loci
