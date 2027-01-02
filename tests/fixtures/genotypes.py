"""Synthetic genotypes with linkage disequilibrium, for the simulation tests."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.special import ndtri

from epispectra.validate.sim import Window

_MAF_RANGE = (0.02, 0.5)  # log-uniform: most variants are rare, as in real data
_RHO_IN_BLOCK, _RHO_BETWEEN = 0.95, 0.2
_P_BREAK = 0.05  # chance that a pair of neighbours lies across a recombination hotspot


def synthetic_genotypes(n: int, m: int, seed: int) -> NDArray[np.int8]:
    """Genotypes (0, 1, 2) of ``n`` samples at ``m`` variants, none of them monomorphic.

    Each haplotype is a latent Gaussian AR(1) series along the variants, cut at the
    normal quantile of the allele frequency, so that neighbouring columns are correlated.
    """
    rng = np.random.default_rng(seed)
    low, high = np.log(_MAF_RANGE[0]), np.log(_MAF_RANGE[1])
    maf = np.exp(rng.uniform(low, high, m))
    frequency = np.where(rng.random(m) < 0.5, maf, 1.0 - maf)
    rho = np.where(rng.random(m) < _P_BREAK, _RHO_BETWEEN, _RHO_IN_BLOCK)
    g = np.zeros((n, m), dtype=np.int8)
    latent = rng.standard_normal(2 * n)
    for j in range(m):
        latent = rho[j] * latent + np.sqrt(1.0 - rho[j] ** 2) * rng.standard_normal(2 * n)
        allele = latent < ndtri(frequency[j])
        column = allele[:n].astype(np.int8) + allele[n:].astype(np.int8)
        if column.min() == column.max():  # possible only in very small samples
            column[0] = 1 if column[0] != 1 else 0
        g[:, j] = column
    return g


def _standardize(g: NDArray[np.int8]) -> NDArray[np.float64]:
    values = g.astype(np.float64)
    return (values - values.mean(axis=0)) / values.std(axis=0)


def standardized_genotypes(n: int, m: int, seed: int) -> NDArray[np.float64]:
    """``synthetic_genotypes`` with every column at mean 0 and variance 1 (1/n)."""
    return _standardize(synthetic_genotypes(n, m, seed))


def synthetic_windows(n_windows: int, n: int, m: int, seed: int) -> list[Window]:
    """Windows for the simulation, each with its own genotypes."""
    windows: list[Window] = []
    for i, child in enumerate(np.random.SeedSequence(seed).spawn(n_windows)):
        g = synthetic_genotypes(n, m, int(child.generate_state(1)[0]))
        frequency = g.mean(axis=0) / 2.0
        maf = np.minimum(frequency, 1.0 - frequency)
        windows.append(Window(id=f"w{i:04d}", x=_standardize(g), maf=maf))
    return windows
