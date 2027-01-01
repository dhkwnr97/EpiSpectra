"""Synthetic GWAS summary statistics without LD, in GWAS-SSF columns."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import polars as pl
from numpy.typing import NDArray
from scipy.stats import norm

from epispectra.m0.harmonize import GWAS_SSF
from epispectra.m0.refseq import RefGenome


@dataclass(frozen=True)
class SynthLocus:
    chrom: str
    causal_pos: int
    z: float
    n_variants: int = 400
    span: int = 400_000


def synth_sumstats(
    genome: RefGenome,
    loci: Sequence[SynthLocus],
    n_background: int = 20_000,
    n_total: int = 100_000,
    seed: int = 0,
) -> pl.DataFrame:
    """SNVs of the given loci plus background SNVs; NEA is the reference base.

    A locus has ``n_variants`` variants within ``span`` around its causal variant,
    which has the given z. Every other z is N(0, 1).
    """
    rng = np.random.default_rng(seed)
    lengths = genome.lengths()
    used: dict[str, set[int]] = {name: set() for name in lengths}
    chroms: list[str] = []
    positions: list[int] = []
    causal: dict[int, float] = {}  # row index -> z

    def draw(chrom: str, low: int, high: int, count: int) -> None:
        """Add ``count`` unused 1-based positions of ``[low, high]``."""
        taken = used[chrom]
        inside = sum(low <= p <= high for p in taken)
        if high - low + 1 - inside < count:
            raise ValueError(f"{chrom}:{low}-{high} has no room for {count} variants")
        added = 0
        while added < count:
            for p in rng.integers(low, high + 1, size=count - added).tolist():
                if p not in taken:
                    taken.add(p)
                    chroms.append(chrom)
                    positions.append(p)
                    added += 1

    for locus in loci:
        if locus.causal_pos in used[locus.chrom]:
            raise ValueError(f"causal position {locus.causal_pos} is already used")
        causal[len(positions)] = locus.z
        used[locus.chrom].add(locus.causal_pos)
        chroms.append(locus.chrom)
        positions.append(locus.causal_pos)
        low = max(1, locus.causal_pos - locus.span // 2)
        high = min(lengths[locus.chrom], locus.causal_pos + locus.span // 2)
        draw(locus.chrom, low, high, locus.n_variants - 1)

    sizes = np.array(list(lengths.values()), dtype=np.float64)
    counts = rng.multinomial(n_background, sizes / sizes.sum())
    for (chrom, length), count in zip(lengths.items(), counts.tolist(), strict=True):
        draw(chrom, 1, length, count)

    n_rows = len(positions)
    z: NDArray[np.float64] = rng.standard_normal(n_rows)
    for row, value in causal.items():
        z[row] = value
    eaf = rng.uniform(0.05, 0.95, n_rows)
    se = np.sqrt(1.0 / (2.0 * n_total * eaf * (1.0 - eaf)))
    sequences = {name: genome.fetch(name, 0, length) for name, length in lengths.items()}
    nea = [sequences[c][p - 1] for c, p in zip(chroms, positions, strict=True)]
    shift = rng.integers(1, 4, size=n_rows).tolist()
    ea = ["ACGT"[("ACGT".index(ref) + k) % 4] for ref, k in zip(nea, shift, strict=True)]
    columns = {
        "chrom": [name.removeprefix("chr") for name in chroms],
        "pos": positions,
        "ea": ea,
        "nea": nea,
        "beta": z * se,
        "odds_ratio": pl.Series([None] * n_rows, dtype=pl.Float64),
        "se": se,
        "p": 2.0 * norm.sf(np.abs(z)),
        "eaf": eaf,
        "n": np.full(n_rows, n_total),
        "info": rng.uniform(0.9, 1.0, n_rows),
    }
    return pl.DataFrame({GWAS_SSF[name]: values for name, values in columns.items()})
