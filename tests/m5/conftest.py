"""Inputs of ``integrate`` for the M5 tests."""

import math
from collections.abc import Collection, Sequence
from typing import Any, NamedTuple

import numpy as np
import polars as pl
import pytest
from numpy.typing import NDArray

from epispectra.config import SequenceConfig
from epispectra.core.abf import log_abf
from epispectra.core.candidates import select_candidates
from epispectra.core.eb import LocusBatch
from epispectra.core.posterior import log_posterior
from epispectra.core.theta import ANNOTATIONS, LOCAL, prespecified_theta
from epispectra.m1.finemap import pass1
from epispectra.m5.integrate import assemble_annotations, integrate
from epispectra.panel.traits import HOLDOUT_CHROMS
from tests.m1.conftest import LocusTables, synthetic_tables, tables_from


def lookup_table(variant_ids: pl.Series, impact: NDArray[np.float64] | list[float]) -> pl.DataFrame:
    """An ``M2_VARIANT`` table with synthetic scores."""
    return pl.DataFrame({"variant_id": variant_ids, "ag_impact": impact}).select(
        "variant_id",
        pl.col("ag_impact").alias("avi"),
        "ag_impact",
        pl.lit("avi").alias("ag_source"),
        pl.lit("fake").alias("backend"),
        pl.lit("synthetic").alias("model_version"),
        pl.lit(False).alias("backend_missing"),
    )


def m5_args(tables: LocusTables, seq: SequenceConfig, m2: pl.DataFrame | None) -> dict[str, Any]:
    """Run pass 1 and return the table arguments of ``integrate``."""
    variants, loci = pass1(tables.bf, tables.local, prespecified_theta(), seq, tables.loci)
    annot = assemble_annotations(variants.filter("is_candidate"), tables.local, m2)
    return {"m1_variants": variants, "m1_loci": loci, "m0": tables.m0, "annot": annot}


@pytest.fixture
def m5_tables() -> LocusTables:
    return synthetic_tables()


@pytest.fixture
def m5_inputs(m5_tables: LocusTables) -> dict[str, Any]:
    ids = m5_tables.bf["variant_id"]
    impact = np.random.default_rng(3).random(ids.len()) ** 4
    return m5_args(m5_tables, SequenceConfig(), lookup_table(ids, impact))


@pytest.fixture
def m5_inputs_full_and_candidates(
    m5_tables: LocusTables,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Alpha of each candidate with scope all and with scope candidates, and its locus bound.

    The scores are the worst case: 1 outside the candidate set and 0 inside it.
    """
    seq = SequenceConfig(max_candidates_per_locus=30)
    ids = m5_tables.bf["variant_id"]
    chosen = m5_args(m5_tables, seq, None)["m1_variants"]["is_candidate"].to_numpy()
    m2 = lookup_table(ids, (~chosen).astype(np.float64))
    full, cand = (
        integrate(**m5_args(m5_tables, s, m2), theta=prespecified_theta(), mode="fixed", w=0.04)
        for s in (SequenceConfig(scope="all"), seq)
    )
    joined = cand.posterior.join(
        full.posterior.select("variant_id", full="alpha"), on="variant_id", maintain_order="left"
    ).join(cand.loci.select("locus_id", "excluded_mass_bound"), on="locus_id", maintain_order="left")
    return (
        joined["full"].to_numpy(),
        joined["alpha"].to_numpy(),
        joined["excluded_mass_bound"].to_numpy(),
    )


class Planted(NamedTuple):
    inputs: dict[str, Any]
    low_budget: dict[str, Any]  # the same loci with one candidate per locus
    ids: dict[str, str]  # case name -> variant_id


@pytest.fixture
def m5_inputs_with_planted_cases() -> Planted:
    """Three loci whose candidates are the planted variants.

    - chr1: ``boosted`` has a weaker signal than ``plain`` but all local annotations.
    - chr2: ``first`` and ``second`` have nearly the same signal.
    - chr3: ``alone`` is the only candidate.
    """
    none, every = (0.0, 0, 0), (1.0, 1, 1)
    planted = {
        "plain": ("chr1", 1_000_000, 6.0, none),
        "boosted": ("chr1", 1_001_000, 5.4, every),
        "first": ("chr2", 1_000_000, 6.0, none),
        "second": ("chr2", 1_001_000, 5.9, none),
        "alone": ("chr3", 1_000_000, 8.0, none),
    }
    rows = [*planted.values(), *((f"chr{i}", 1_002_000, 1.0, none) for i in (1, 2, 3))]
    tables = tables_from([row[:3] for row in rows], [row[3] for row in rows])
    ids = {name: f"{chrom}:{pos}:A:C" for name, (chrom, pos, *_) in planted.items()}
    ambiguous = pl.col("variant_id") == ids["second"]
    flags = pl.when(ambiguous).then(pl.lit(["direction_ambiguous", "strand_flipped"])).otherwise("flags")
    tables = LocusTables(tables.m0.with_columns(flags=flags), tables.loci, tables.bf, tables.local)
    # ``plain`` has no row, and the row of ``alone`` says that the score is missing.
    found = tables.bf["variant_id"].filter(tables.bf["variant_id"] != ids["plain"])
    missing = pl.col("variant_id") == ids["alone"]
    m2 = lookup_table(found, [0.0] * found.len()).with_columns(
        backend_missing=missing, ag_impact=pl.when(~missing).then("ag_impact")
    )
    return Planted(
        m5_args(tables, SequenceConfig(), m2), m5_args(tables, SequenceConfig(max_lookups=3), m2), ids
    )


# --- inputs of ``estimate_eb`` -----------------------------------------------------

# 45 loci to estimate from, and 15 held-out ones.
CHROMS_60 = [f"chr{i}" for i in (1, 2, 3, 4, 5, 6, 7, 9, 10)] * 5 + ["chr8"] * 9 + ["chr22"] * 6


def eb_case(
    chroms: Sequence[str],
    misleading: Collection[str] = (),
    tight: Collection[int] = (),
    seed: int = 0,
    n_variants: int = 200,
) -> dict[str, Any]:
    """The arguments of ``estimate_eb``, without ``cfg`` and ``seed``, for simulated loci.

    Neighbouring variants have correlated z-scores, so that a locus has several
    candidates and only the annotations can tell them apart. Every variant has each
    annotation with probability 0.2, but the causal variant of a locus has all of them,
    or none if the chromosome is in ``misleading``. The candidates are those of pass 1
    with the pre-specified weights, at the default coverage of 0.999, or of 0.9 for the
    loci ``tight``, as a cap on their number would leave them.
    """
    rng = np.random.default_rng(seed)
    rho, v, w = 0.95, 4e-4, 0.04
    place = np.arange(n_variants)
    log_bf: list[NDArray[np.float64]] = []
    annotations: list[NDArray[np.float64]] = []
    chosen: list[NDArray[np.bool_]] = []
    frozen = prespecified_theta()
    for locus, chrom in enumerate(chroms):
        a = (rng.random((n_variants, len(ANNOTATIONS))) < 0.2).astype(np.float64)
        causal = int(rng.integers(n_variants))
        a[causal] = 0.0 if chrom in misleading else 1.0
        a[:, 4] = a[:, 3] * a[:, 0]  # ag_x_ctx
        noise = rng.standard_normal(n_variants)
        for j in range(1, n_variants):
            noise[j] = rho * noise[j - 1] + math.sqrt(1 - rho**2) * noise[j]
        z = rng.uniform(6.0, 9.0) * rho ** np.abs(place - causal) + noise
        bf = log_abf(z, np.full(n_variants, v), w)
        alpha = np.exp(log_posterior(bf, a[:, :3] @ frozen.vector(LOCAL))[0])
        log_bf.append(bf)
        annotations.append(a)
        chosen.append(select_candidates(alpha, 0.9 if locus in tight else 0.999))
    bf, a, mask = np.concatenate(log_bf), np.concatenate(annotations), np.concatenate(chosen)
    sizes = [int(part.sum()) for part in chosen]
    return {
        "cand": LocusBatch(bf[mask], a[mask], np.cumsum([0, *sizes]), ANNOTATIONS),
        "window_local": LocusBatch(
            bf, a[:, :3], np.arange(len(chroms) + 1, dtype=np.int64) * n_variants, LOCAL
        ),
        "locus_chroms": list(chroms),
        "pass1_candidate": mask,
        "theta_frozen": frozen,
    }


@pytest.fixture
def eb_inputs() -> dict[str, Any]:
    """60 loci, 15 of them held out, where the causal variants carry the annotations everywhere."""
    return eb_case(CHROMS_60)


@pytest.fixture
def eb_inputs_29_loci() -> dict[str, Any]:
    """29 loci to estimate from. The 15 held-out ones must not count for the minimum."""
    return eb_case(["chr1"] * 29 + ["chr8"] * 9 + ["chr22"] * 6)


@pytest.fixture
def eb_inputs_adversarial_holdout() -> dict[str, Any]:
    """The causal variants carry the annotations, but on chr8 and chr22 they have none."""
    return eb_case(CHROMS_60, misleading=HOLDOUT_CHROMS)


@pytest.fixture
def eb_inputs_tight_candidates() -> dict[str, Any]:
    """The loci of ``eb_inputs``, 15 of them with candidates that cover only 0.9.

    The bound of these starts from up to 0.1 of mass left out, times e^R = 8 in odds. They
    are a quarter of all loci and none is held out, so that the other check still passes.
    """
    return eb_case(CHROMS_60, tight=range(0, 45, 3))
