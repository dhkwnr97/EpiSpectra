"""Build the locus batches of the panel traits and fit the local prior weights to them.

The estimation is the empirical Bayes objective of ``epispectra.core.eb`` pooled over
traits, with the local annotations only and every variant of each locus window.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
from numpy.typing import NDArray

from epispectra import __version__
from epispectra.bundle.reader import Bundle
from epispectra.config import FinemapConfig, InputConfig, LociConfig
from epispectra.core.eb import (
    FitResult,
    LocusBatch,
    bootstrap_theta,
    concat_batches,
    fit_theta,
    mean_log_marginal,
)
from epispectra.core.theta import LOCAL, LOOKUP, PRESPECIFIED, Theta
from epispectra.m0.harmonize import Filters, harmonize, read_sumstats
from epispectra.m0.liftover import Lifter
from epispectra.m0.refseq import RefGenome
from epispectra.m1.finemap import compute_bf, locus_slices, resolve_w
from epispectra.m1.loci import assign_variants, define_loci
from epispectra.m3.context import annotate_context
from epispectra.m4.links import annotate_links
from epispectra.panel.traits import EST_CHROMS, HOLDOUT_CHROMS, PanelTrait

_MAX_FAILED = 0.05  # share of bootstrap replicates
_QUANTILES = (0.025, 0.975)
_STARTS: tuple[dict[str, float], ...] = (
    dict.fromkeys(LOCAL, 0.0),
    {name: PRESPECIFIED[name] for name in LOCAL},
)
_LOCI_COLUMNS = ("locus_id", "chrom", "start", "end")


@dataclass(frozen=True)
class M0Counts:
    """What harmonisation did with the rows of a file, genome-wide."""

    rows_read: int
    rows_kept: int
    dropped: Mapping[str, int]  # by M0's reason; only the reasons that dropped a row
    strand_flipped: int = 0  # kept rows that match the reference on the other strand only


@dataclass(frozen=True)
class TraitBatch:
    batch: LocusBatch  # names == LOCAL, every variant of each locus window
    loci: pl.DataFrame  # locus_id, chrom, start, end (BED), in the order of the batch
    counts: M0Counts


def build_trait_batch(
    trait: PanelTrait,
    sumstats: Path,
    bundle: Bundle,
    genome: RefGenome,
    lifter: Lifter | None,
    exclude_windows: Sequence[tuple[str, int, int]],
    chroms: Sequence[str] = EST_CHROMS,
    *,
    columns: Mapping[str, str] | None = None,
) -> TraitBatch:
    """The loci of one trait on ``chroms``, with Bayes factors and local annotations.

    Loci are defined genome-wide with the default settings, so the limit on their
    number is taken over all chromosomes; of the kept ones those on ``chroms`` stay,
    except those that overlap one of ``exclude_windows`` (BED, like the loci table).
    ``columns`` maps standard names to names in the file.
    """
    held_out = sorted(set(chroms) & set(HOLDOUT_CHROMS))
    if held_out:
        raise ValueError(f"holdout chromosomes cannot be used: {', '.join(held_out)}")
    cfg = InputConfig(
        sumstats=sumstats,
        build=trait.build,
        trait_type=trait.trait_type,
        n_total=trait.n_total,
        case_fraction=trait.case_fraction,
        ancestry=trait.ancestry,
        columns=dict(columns or {}),
    )
    # Held by the list alone, so that harmonize can free the input as it goes.
    raw = [read_sumstats(sumstats, cfg.columns)]
    rows_read = raw[0].height
    variants, dropped = harmonize(raw.pop(), cfg, genome, lifter, Filters())
    flipped = variants["flags"].list.contains("strand_flipped").sum()
    counts = M0Counts(rows_read, variants.height, dropped, int(flipped))
    loci = define_loci(variants, LociConfig())
    use = pl.col("chrom").is_in(list(chroms))
    for chrom, start, end in exclude_windows:
        use &= ~((pl.col("chrom") == chrom) & (pl.col("start") < end) & (pl.col("end") > start))
    loci = loci.filter((pl.col("status") == "kept") & use)
    assigned = assign_variants(variants, loci)
    del variants
    if assigned.is_empty():
        empty = LocusBatch(
            log_bf=np.zeros(0),
            a=np.zeros((0, len(LOCAL))),
            offsets=np.zeros(1, dtype=np.int64),
            names=LOCAL,
        )
        return TraitBatch(empty, loci.select(_LOCI_COLUMNS), counts)

    bf = compute_bf(assigned, resolve_w(FinemapConfig(), trait.trait_type))
    slices = locus_slices(bf)
    # Both tables have one row per variant, in the order of ``assigned``.
    context = annotate_context(assigned, bundle, trait.context_groups)
    links = annotate_links(assigned, bundle, trait.context_groups)[1]
    annotations = {
        "ctx_active": context["ctx_active"],
        "e2g_linked": links["e2g_linked"],
        "coding_splice": links["coding_splice"],
    }
    batch = LocusBatch(
        log_bf=bf["log_bf"].to_numpy().astype(np.float64, copy=True),
        a=np.column_stack([annotations[name].to_numpy().astype(np.float64) for name in LOCAL]),
        offsets=np.array([0, *(rows.stop for rows in slices.values())], dtype=np.int64),
        names=LOCAL,
    )
    order = pl.DataFrame({"locus_id": list(slices)}, schema={"locus_id": pl.String})
    return TraitBatch(
        batch,
        order.join(loci.select(_LOCI_COLUMNS), on="locus_id", how="left", maintain_order="left"),
        counts,
    )


@dataclass(frozen=True)
class PanelFit:
    theta: Theta  # local: estimates with intervals; lookup: the pre-specified values
    fit: FitResult
    boot: NDArray[np.float64]  # (successful replicates, len(LOCAL))
    per_trait: dict[str, dict[str, float]]
    leave_one_out: dict[str, dict[str, float]]  # keyed by the trait that is left out
    per_ancestry: dict[str, dict[str, float]]
    n_loci: dict[str, int]
    n_boot_failed: int = 0
    ridge_lambda: float = 1.0
    seed: int = 20270101
    notes: tuple[str, ...] = ()  # why an estimate is NaN


def _subset_fit(
    batches: Sequence[LocusBatch], ridge_lambda: float, what: str, notes: list[str]
) -> dict[str, float]:
    """The point estimate on a subset of the traits; NaN with a note if it cannot be made."""
    nothing = dict.fromkeys(LOCAL, float("nan"))
    if sum(batch.n_loci for batch in batches) == 0:
        notes.append(f"{what}: no estimate, the subset has no locus")
        return nothing
    try:
        joined = concat_batches(batches)[0]
        fit = fit_theta(joined, LOCAL, {}, _STARTS, ridge_lambda)
    except (ValueError, ArithmeticError) as error:
        notes.append(f"{what}: no estimate, the fit failed ({type(error).__name__})")
        return nothing
    return {name: fit.theta[name] for name in LOCAL}


def _bootstrap(
    batch: LocusBatch,
    groups: NDArray[np.int64],
    ridge_lambda: float,
    n_boot: int,
    seed: int,
) -> tuple[NDArray[np.float64], int]:
    """Two-stage replicates that succeeded, and the number of those that failed.

    One call of ``bootstrap_theta`` per replicate, each with its own seed derived from
    ``seed``, so that a failing replicate does not lose the others.
    """
    replicates: list[NDArray[np.float64]] = []
    for child in np.random.SeedSequence(seed).generate_state(n_boot):
        try:
            one = bootstrap_theta(
                batch, LOCAL, {}, _STARTS, ridge_lambda, n_boot=1, seed=int(child), groups=groups
            )[0]
        except (ValueError, ArithmeticError):
            continue
        if np.isfinite(one).all():
            replicates.append(one)
    failed = n_boot - len(replicates)
    if failed > _MAX_FAILED * n_boot:
        raise RuntimeError(f"{failed} of {n_boot} bootstrap replicates failed, more than 5%")
    return np.array(replicates, dtype=np.float64).reshape(len(replicates), len(LOCAL)), failed


def fit_panel(
    batches: Mapping[str, LocusBatch],
    ancestry: Mapping[str, str],
    ridge_lambda: float = 1.0,
    n_boot: int = 200,
    seed: int = 20270101,
) -> PanelFit:
    """Fit the local weights to the pooled loci of all traits.

    The intervals are the 2.5% and 97.5% quantiles of a two-stage bootstrap (traits,
    then loci within a trait). The lookup weights are the pre-specified ones. The
    per-trait, leave-one-out and per-ancestry values are point estimates.
    """
    traits = sorted(batches)  # the result does not depend on the order of the mapping
    missing = [name for name in traits if name not in ancestry]
    if missing:
        raise ValueError(f"no ancestry for: {', '.join(missing)}")
    if any(batches[name].names != LOCAL for name in traits):
        raise ValueError(f"every batch must have the annotation names {LOCAL}")
    if sum(batches[name].n_loci for name in traits) == 0:
        raise ValueError("the panel has no locus")

    joined, groups = concat_batches([batches[name] for name in traits])
    fit = fit_theta(joined, LOCAL, {}, _STARTS, ridge_lambda)
    boot, failed = _bootstrap(joined, groups, ridge_lambda, n_boot, seed)
    del joined
    low, high = np.quantile(boot, _QUANTILES, axis=0)

    notes: list[str] = []
    per_trait = {
        name: _subset_fit([batches[name]], ridge_lambda, f"trait {name}", notes) for name in traits
    }
    leave_one_out = {
        name: _subset_fit(
            [batches[other] for other in traits if other != name],
            ridge_lambda,
            f"leaving out {name}",
            notes,
        )
        for name in traits
    }
    per_ancestry = {
        group: _subset_fit(
            [batches[name] for name in traits if ancestry[name] == group],
            ridge_lambda,
            f"ancestry {group}",
            notes,
        )
        for group in sorted({ancestry[name] for name in traits})
    }
    theta = Theta(
        values={
            **{name: fit.theta[name] for name in LOCAL},
            **{name: PRESPECIFIED[name] for name in LOOKUP},
        },
        source={"local": "panel", "lookup": "prespecified"},
        version=f"panel-{__version__}",
        intervals={name: (float(low[i]), float(high[i])) for i, name in enumerate(LOCAL)},
    )
    return PanelFit(
        theta=theta,
        fit=fit,
        boot=boot,
        per_trait=per_trait,
        leave_one_out=leave_one_out,
        per_ancestry=per_ancestry,
        n_loci={name: batches[name].n_loci for name in traits},
        n_boot_failed=failed,
        ridge_lambda=ridge_lambda,
        seed=seed,
        notes=tuple(notes),
    )


def validation_table(val_batches: Mapping[str, LocusBatch], theta: Theta) -> pl.DataFrame:
    """Per trait, the mean log marginal likelihood per locus: local weights and uniform.

    The lookup annotations are absent: this is the local-only model. NaN for a trait
    without a validation locus.
    """
    rows: list[tuple[str, int, float, float, float]] = []
    for trait_id in sorted(val_batches):
        batch = val_batches[trait_id]
        local = uniform = float("nan")
        if batch.n_loci:
            local = mean_log_marginal(theta.vector(batch.names), batch)
            uniform = mean_log_marginal(np.zeros(len(batch.names)), batch)
        rows.append((trait_id, batch.n_loci, local, uniform, local - uniform))
    schema: dict[str, type[pl.DataType]] = {
        "trait_id": pl.String,
        "n_loci": pl.UInt32,
        "mean_log_marginal_local": pl.Float64,
        "mean_log_marginal_uniform": pl.Float64,
        "diff": pl.Float64,
    }
    return pl.DataFrame(rows, schema=schema, orient="row")
