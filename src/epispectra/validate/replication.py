"""V3: replication between two cohorts of one trait (A8).

A target is a (discovery locus, variant) whose PIP in the discovery run reaches the
threshold; it fails when the replication run does not hold the variant in a 95% credible
set. The prior and the uniform prior are judged the same way in both runs: the prior by
``pip`` and ``in_cs95`` of the candidates, the uniform prior by ``alpha_uniform`` of every
variant of the window and the credible set of those values.
"""

import math
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from epispectra.config import load_config
from epispectra.m1.finemap import locus_slices
from epispectra.m5.integrate import uniform_credible_set
from epispectra.panel.traits import HOLDOUT_CHROMS, VAL_CHROMS
from epispectra.validate.metrics import cluster_bootstrap, regions
from epispectra.validate.report import InputLoader, ItemResult, uses_backend

METHODS = ("prior", "uniform")
TARGET = "target"
NOT_IN_INPUT = "not in the replication input"
OUTSIDE_LOCI = "outside the kept replication loci"
POOLED = "pooled"
_PIP_MINS = (0.9, 0.5)  # A8 is judged at the first; the second is for reference
_LEVEL = 0.95
_N_BOOT = 2000
_SEED = 20270101
_MARGIN = 0.05
# The controller's choice (ruling S12): an interval of fewer clusters is not judged.
_MIN_CLUSTERS = 20
_MAX_DROPPED = 0.05  # share of the bootstrap replicates
_CRITERION = (
    "upper 95% end of the failure rate difference, prior - uniform, pooled over the pairs "
    "at PIP >= 0.9 on the validation chromosomes, is below 0.05"
)
_NOTE = (
    "Both cohorts are analysed with the same prior, so part of the agreement under the prior "
    "comes from sharing it. This item only checks that the prior does not harm replication."
)
_STATS: dict[str, type[pl.DataType]] = {
    "rate_prior": pl.Float64,
    "rate_uniform": pl.Float64,
    "n_prior": pl.Int64,
    "n_uniform": pl.Int64,
    "diff": pl.Float64,
    "ci_low": pl.Float64,
    "ci_high": pl.Float64,
    "n_clusters": pl.Int64,
    "n_dropped": pl.Int64,
}


def uniform_set(windows: pl.DataFrame, level: float) -> pl.DataFrame:
    """``locus_id``, ``variant_id`` and ``in_set``: whether a variant is in the credible set
    of ``alpha_uniform`` over its whole window. ``windows`` is an ``m1_variants`` table.

    Equal values are ordered as stage m5 orders them for ``in_cs95_uniform``.
    """
    alpha = windows["alpha_uniform"].to_numpy()
    id_rank = windows["variant_id"].rank("ordinal").cast(pl.Int64).to_numpy()
    in_set = np.zeros(windows.height, dtype=np.bool_)
    for rows in locus_slices(windows).values():
        in_set[rows] = uniform_credible_set(alpha[rows], id_rank[rows], level)[1]
    return windows.select("locus_id", "variant_id", in_set=pl.Series(in_set))


@dataclass(frozen=True)
class _Run:
    """What V3 reads of one run."""

    loci: pl.DataFrame  # locus_id, chrom, start, end: the kept loci
    posterior: pl.DataFrame  # locus_id, variant_id, pip, in_cs95
    windows: pl.DataFrame  # locus_id, variant_id, alpha_uniform
    m0: pl.DataFrame  # variant_id, chrom, pos
    level: float


def _read_run(run_dir: Path, loader: InputLoader) -> _Run:
    return _Run(
        loci=loader.table(run_dir / "m1_loci.parquet", ("locus_id", "chrom", "start", "end")),
        posterior=loader.table(run_dir / "m5_posterior.parquet"),
        windows=loader.table(run_dir / "m1_variants.parquet"),
        m0=loader.table(run_dir / "m0_variants.parquet", ("variant_id", "chrom", "pos")),
        level=load_config(run_dir / "config.resolved.yaml").finemap.credible_level,
    )


def _targets(disc: _Run, rep: _Run, chroms: Collection[str], pip_min: float) -> pl.DataFrame:
    columns = ("locus_id", "variant_id", "method")
    found = pl.concat(
        [
            table.filter(pl.col(value) >= pip_min).with_columns(method=pl.lit(method)).select(columns)
            for method, table, value in (
                ("prior", disc.posterior, "pip"),
                ("uniform", disc.windows, "alpha_uniform"),
            )
        ]
    )
    found = found.join(disc.loci, on="locus_id", how="left", validate="m:1").filter(
        pl.col("chrom").is_in(list(chroms))
    )
    position = rep.m0.select("variant_id", rep_chrom="chrom", rep_pos="pos").unique("variant_id")
    found = found.join(position, on="variant_id", how="left")
    # BED: a 1-based position is inside if start < pos <= end.
    inside = (
        found.filter(pl.col("rep_pos").is_not_null())
        .select("variant_id", "rep_chrom", "rep_pos")
        .join(rep.loci.select("chrom", "start", "end"), left_on="rep_chrom", right_on="chrom")
        .filter(pl.col("start") < pl.col("rep_pos"), pl.col("rep_pos") <= pl.col("end"))
        .select("variant_id", inside=pl.lit(True))
        .unique()
    )
    in_set = pl.concat(
        [
            table.group_by("variant_id")
            .agg(pl.col(value).any().alias("in_set"))
            .with_columns(method=pl.lit(method))
            for method, table, value in (
                ("prior", rep.posterior, "in_cs95"),
                ("uniform", uniform_set(rep.windows, rep.level), "in_set"),
            )
        ]
    )
    status = (
        pl.when(pl.col("rep_pos").is_null())
        .then(pl.lit(NOT_IN_INPUT))
        .when(pl.col("inside").is_null())
        .then(pl.lit(OUTSIDE_LOCI))
        .otherwise(pl.lit(TARGET))
    )
    return (
        found.join(inside, on="variant_id", how="left")
        .join(in_set, on=["variant_id", "method"], how="left")
        .with_columns(status=status)
        .with_columns(
            failed=pl.when(pl.col("status") == TARGET).then(~pl.col("in_set").fill_null(False))
        )
        .sort("method", "locus_id", "variant_id")
        .select(*("variant_id", "locus_id", "method", "failed"), "chrom", "start", "end", "status")
    )


def replication_targets(
    disc_run: Path,
    rep_run: Path,
    chroms: Collection[str],
    pip_min: float = 0.9,
    loader: InputLoader | None = None,
) -> pl.DataFrame:
    """Every (discovery locus, variant) of each method with a PIP of at least ``pip_min`` on
    ``chroms``, with its ``status``: ``TARGET``, or why it is left out of the denominator.

    ``failed`` is null for those left out. The tables are read through ``loader``, without
    one with the rows of chr8 and chr22 dropped.
    """
    loader = loader or InputLoader()
    return _targets(_read_run(disc_run, loader), _read_run(rep_run, loader), chroms, pip_min)


def _failures(targets: pl.DataFrame) -> pl.DataFrame:
    return targets.filter(pl.col("status") == TARGET).drop("status")


def replication_failures(
    disc_run: Path,
    rep_run: Path,
    chroms: Collection[str],
    pip_min: float = 0.9,
    loader: InputLoader | None = None,
) -> pl.DataFrame:
    """``variant_id``, ``locus_id`` (discovery), ``method``, ``failed``, and ``chrom``,
    ``start`` and ``end`` of the discovery locus: the targets of one direction."""
    return _failures(replication_targets(disc_run, rep_run, chroms, pip_min, loader))


def cluster_column(
    fails: pl.DataFrame, pair: str, loci: pl.DataFrame | None = None
) -> pl.DataFrame:
    """``fails`` of both directions of a pair with the column ``cluster``.

    The two directions look at the same regions, so a cluster is a connected component of
    the union of the discovery-locus intervals, not a locus of one direction (ruling S11).
    ``loci`` are all kept loci of both directions: one without a target can connect two
    that have one (ruling S26). Without it only the loci of ``fails`` are joined.
    """
    interval = ["chrom", "start", "end"]
    union = fails.select(interval)
    if loci is not None:
        union = pl.concat([union, loci.select(interval)])
    union = union.unique(maintain_order=True)
    names = regions(union["chrom"].to_list(), union["start"].to_list(), union["end"].to_list())
    union = union.with_columns(cluster=pl.Series([f"{pair}|{n}" for n in names], dtype=pl.String))
    return fails.join(union, on=interval, how="left", validate="m:1", maintain_order="left")


def _rate_diff(counts: pl.DataFrame) -> float:
    n_prior, n_uniform, f_prior, f_uniform = (
        int(counts[c].sum()) for c in ("n_prior", "n_uniform", "f_prior", "f_uniform")
    )
    if not n_prior or not n_uniform:
        return math.nan
    return f_prior / n_prior - f_uniform / n_uniform


def failure_rate_diff(
    fails: pl.DataFrame, n_boot: int = _N_BOOT, seed: int = _SEED
) -> dict[str, Any]:
    """``rate_prior``, ``rate_uniform``, ``n_prior``, ``n_uniform``, ``diff`` (prior -
    uniform), ``ci_low``, ``ci_high``, ``n_clusters``, ``n_dropped``.

    The interval resamples whole clusters: the column ``cluster`` of ``fails`` if it has
    one, else ``locus_id``. A replicate without a target of one of the methods is dropped.
    A value that cannot be computed is None.
    """
    cluster = "cluster" if "cluster" in fails.columns else "locus_id"
    # One row per cluster, so that a replicate adds counts instead of copying rows.
    counts = fails.group_by(cluster, maintain_order=True).agg(
        *(
            expression
            for m in METHODS
            for expression in (
                (pl.col("method") == m).sum().alias(f"n_{m}"),
                (pl.col("failed") & (pl.col("method") == m)).sum().alias(f"f_{m}"),
            )
        )
    )
    n = {m: int(counts[f"n_{m}"].sum()) for m in METHODS}
    rate = {m: int(counts[f"f_{m}"].sum()) / n[m] if n[m] else None for m in METHODS}
    interval = cluster_bootstrap(counts, _rate_diff, cluster, n_boot, seed)
    diff, low, high = (None if math.isnan(v) else v for v in interval)
    if diff is None:
        low = high = None
    return {
        "rate_prior": rate["prior"],
        "rate_uniform": rate["uniform"],
        "n_prior": n["prior"],
        "n_uniform": n["uniform"],
        "diff": diff,
        "ci_low": low,
        "ci_high": high,
        "n_clusters": counts.height,
        "n_dropped": interval.n_dropped,
    }


def a8_entry(stats: Mapping[str, Any], n_boot: int = _N_BOOT) -> dict[str, object]:
    """The verdict of A8 from the result of ``failure_rate_diff`` for the pooled targets."""
    if not stats["n_prior"] or not stats["n_uniform"]:
        reason = "a method has no target"
    elif stats["n_clusters"] < _MIN_CLUSTERS:
        reason = f"fewer than {_MIN_CLUSTERS} clusters hold a target"
    elif stats["n_dropped"] > _MAX_DROPPED * n_boot:
        reason = f"more than {_MAX_DROPPED:.0%} of the bootstrap replicates were dropped"
    else:
        reason = None
    if reason is None:
        verdict = "pass" if stats["ci_high"] < _MARGIN else "fail"
    else:
        verdict = "not evaluable"
    entry: dict[str, object] = {"criterion": _CRITERION, "verdict": verdict}
    entry |= {name: stats[name] for name in _STATS}
    entry |= {"bootstrap replicates": n_boot, "scope": "validation chromosomes"}
    return entry if reason is None else entry | {"reason": reason}


def _tables(
    pairs: Sequence[tuple[str, _Run, _Run]], chroms: Collection[str]
) -> tuple[pl.DataFrame, pl.DataFrame, dict[str, Any]]:
    """The result and the excluded tables, and the pooled statistics at the first threshold."""
    results: list[dict[str, Any]] = []
    excluded: list[tuple[float, str, str, str, int]] = []
    judged: dict[str, Any] = {}
    for pip_min in _PIP_MINS:
        pooled_fails: list[pl.DataFrame] = []
        pooled_targets: list[pl.DataFrame] = []
        parts: list[tuple[str, pl.DataFrame, pl.DataFrame]] = []
        for name, a, b in pairs:
            targets = pl.concat([_targets(a, b, chroms, pip_min), _targets(b, a, chroms, pip_min)])
            fails = cluster_column(_failures(targets), name, pl.concat([a.loci, b.loci]))
            parts.append((name, fails, targets))
            pooled_fails.append(fails)
            pooled_targets.append(targets)
        parts.append((POOLED, pl.concat(pooled_fails), pl.concat(pooled_targets)))
        for name, fails, targets in parts:
            stats = failure_rate_diff(fails)
            results.append({"pip_min": pip_min, "pair": name} | stats)
            if name == POOLED and pip_min == _PIP_MINS[0]:
                judged = stats
            for method in METHODS:
                for reason in (NOT_IN_INPUT, OUTSIDE_LOCI):
                    here = targets.filter(pl.col("method") == method, pl.col("status") == reason)
                    excluded.append((pip_min, name, method, reason, here.height))
    return (
        pl.DataFrame(results, schema={"pip_min": pl.Float64, "pair": pl.String} | _STATS),
        pl.DataFrame(excluded, schema=["pip_min", "pair", "method", "reason", "n"], orient="row"),
        judged,
    )


def run_v3(
    pairs: Sequence[tuple[str, Path, Path]], loader: InputLoader, run_notes: Mapping[str, str]
) -> ItemResult:
    """V3 on ``(name, run_a, run_b)`` of each pair, both directions.

    The tables are for the validation chromosomes; with the hold-out open there are the
    same ones once more for chr8 and chr22, without a verdict.
    """
    read = [(name, _read_run(a, loader), _read_run(b, loader)) for name, a, b in pairs]
    sections: dict[str, pl.DataFrame] = {}
    sections["v3_replication"], sections["v3_excluded"], judged = _tables(read, VAL_CHROMS)
    if loader.holdout:
        held = _tables(read, HOLDOUT_CHROMS)
        sections["v3_replication_holdout"], sections["v3_excluded_holdout"] = held[0], held[1]
    notes = {
        "note": _NOTE,
        **run_notes,
        "chromosomes": ", ".join(VAL_CHROMS),
        "unit": "discovery locus and variant, both directions of each pair",
        "bootstrap clusters": "overlapping kept discovery loci of the two directions of a pair",
        "credible level": str(_LEVEL),
        "bootstrap replicates": str(_N_BOOT),
        "seed": str(_SEED),
    }
    sections["v3_notes"] = pl.DataFrame({"key": list(notes), "value": list(notes.values())})
    return ItemResult(
        sections=sections,
        acceptance={"A8": a8_entry(judged)},
        ag_output=uses_backend(run for _, a, b in pairs for run in (a, b)),
    )
