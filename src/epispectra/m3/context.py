"""Observed epigenomic context of the locus variants: stage ``m3``.

A variant is placed on a candidate cis-regulatory element (cCRE) of the bundle and gets
the observed signal of the chosen cell-type groups there. Enrichment measures, per
group, how strongly the posterior of the uniform prior sits on active elements.

A variant covers the BED interval ``[pos - 1, pos - 1 + len(ref))``.
"""

from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import numpy as np
import polars as pl
from numpy.typing import NDArray

from epispectra.bundle.manifest import identity_files
from epispectra.bundle.reader import Bundle
from epispectra.config import config_hash
from epispectra.panel.traits import HOLDOUT_CHROMS
from epispectra.pipeline import RunContext
from epispectra.provenance import StageRecord, make_stage_record, sha256_file
from epispectra.schemas import M3_CONTEXT

STAGE = "m3"
SECTIONS = ("context", "reference")
CONTEXT_OUTPUT = "m3_context.parquet"
ENRICHMENT_OUTPUT = "m3_enrichment.parquet"
GROUPS_OUTPUT = "m3_groups.json"

PROMOTER_CLASSES = frozenset({"PLS"})
ENHANCER_CLASSES = frozenset({"pELS", "dELS"})

# With fewer loci the bootstrap over loci gives a degenerate or far too narrow interval.
AUTO_MIN_LOCI = 10

_MARKS = ("access", "h3k27ac", "h3k4me1", "h3k4me3", "h3k27me3", "ctcf")
_ACTIVE_MARKS = ("access", "h3k27ac")  # ctx_active is the larger of the two
_BF_KEYS = ("locus_id", "variant_id", "chrom", "pos", "alpha_uniform")
_QUANTILES = (0.025, 0.975)
_SELECT_LEVEL = 0.975  # one-sided, for all groups at once
# A standard error, or a range of ln(enrichment), at or below this is rounding noise.
_ZERO = 1e-12
_ENRICHMENT_SCHEMA: dict[str, type[pl.DataType]] = {
    "group": pl.String,
    "enrichment": pl.Float64,
    "ci_low": pl.Float64,
    "ci_high": pl.Float64,
    "select_low": pl.Float64,
    "n_loci": pl.UInt32,
}


def _without_redundant(groups: list[str]) -> list[str]:
    """``all`` holds every biosample, so a list with it means ``all`` alone."""
    return ["all"] if "all" in groups else groups


def _overlapped(
    variants: pl.DataFrame,
    intervals: pl.DataFrame,
    lengths: NDArray[np.int64],
) -> NDArray[np.int64]:
    """For each variant, the row of ``intervals`` that it overlaps most, or -1.

    A variant covers ``lengths`` bases from ``pos - 1``. ``intervals`` is sorted by
    chrom and start, and its intervals do not overlap each other. Of equal overlaps
    the one with the smaller start wins.
    """
    found = np.full(variants.height, -1, dtype=np.int64)
    chroms = variants["chrom"].to_numpy()
    first_base = variants["pos"].to_numpy() - 1
    interval_chroms = intervals["chrom"].to_numpy()
    starts = intervals["start"].to_numpy()
    ends = intervals["end"].to_numpy()
    for chrom in variants["chrom"].unique().to_list():
        rows = np.flatnonzero(chroms == chrom)
        there = np.flatnonzero(interval_chroms == chrom)
        begin, stop = first_base[rows], first_base[rows] + lengths[rows]
        # Without overlaps among them the ends are sorted too, and the intervals that
        # a variant overlaps are the consecutive ones from ``low`` up to ``high``.
        low = np.searchsorted(ends[there], begin, side="right")
        high = np.searchsorted(starts[there], stop, side="left")
        single = high - low == 1
        found[rows[single]] = there[low[single]]
        for i in np.flatnonzero(high - low > 1):  # a long allele
            hit = there[low[i] : high[i]]
            shared = np.minimum(ends[hit], stop[i]) - np.maximum(starts[hit], begin[i])
            found[rows[i]] = hit[np.argmax(shared)]
    return found


def _locate(variants: pl.DataFrame, ccre: pl.DataFrame) -> pl.DataFrame:
    """``ccre_idx``, ``ccre_id`` and ``ccre_class`` of each variant; null outside a cCRE."""
    table = ccre.sort("chrom", "start")
    lengths = variants["ref"].str.len_chars().to_numpy().astype(np.int64)
    rows = _overlapped(variants, table, lengths)
    picked = pl.Series("row", rows, dtype=pl.Int64).replace(-1, None)
    return (
        picked.to_frame()
        .join(
            table.select("ccre_idx", "ccre_id", "ccre_class")
            .with_row_index("row")
            .cast({"row": pl.Int64}),
            on="row",
            how="left",
            maintain_order="left",
        )
        .drop("row")
    )


def _mark_values(
    bundle: Bundle,
    ccre_idx: pl.Series,
    groups: Sequence[str],
    marks: Sequence[str],
) -> pl.DataFrame:
    """``q_<mark>`` in [0, 1] at each cCRE, averaged over the groups by biosample number.

    A group without a value for a mark is left out of that mark; the result is null
    where no group has one and outside a cCRE.
    """
    counts = {row["group"]: row for row in bundle.groups().iter_rows(named=True)}
    located = ccre_idx.to_frame()
    # Integer sums, so that a single group gives exactly q / 255 and order does not matter.
    total = {mark: np.zeros(located.height, dtype=np.int64) for mark in marks}
    weight = {mark: np.zeros(located.height, dtype=np.int64) for mark in marks}
    for group in groups:
        # One group at a time: a real bundle has about 1e6 rows per group.
        signal = located.join(
            bundle.group_signal([group]), on="ccre_idx", how="left", maintain_order="left"
        )
        for mark in marks:
            n = int(counts[group][f"n_{mark}"])
            q = signal[f"q_{mark}"]
            total[mark] += q.fill_null(0).cast(pl.Int64).to_numpy() * n
            weight[mark] += q.is_not_null().to_numpy() * n
    columns: list[pl.Series] = []
    for mark in marks:
        mean = np.full(located.height, np.nan)
        np.divide(total[mark], 255 * weight[mark], out=mean, where=weight[mark] > 0)
        columns.append(pl.Series(f"q_{mark}", mean, dtype=pl.Float64).fill_nan(None))
    return pl.DataFrame(columns)


def group_mark_means(
    bundle: Bundle, ccre_idx: pl.Series, groups: Sequence[str], marks: Sequence[str] = _MARKS
) -> pl.DataFrame:
    """``q_<mark>`` at each cCRE of ``ccre_idx``, as ``annotate_context`` computes it.

    For readers of the observed signal other than the M3 table; ``groups`` are resolved
    as there. The frame has one row per entry of ``ccre_idx``, null where no group has
    a value.
    """
    return _mark_values(bundle, ccre_idx, _without_redundant(bundle.resolve_groups(groups)), marks)


def _ctx_active() -> pl.Expr:
    return pl.max_horizontal(f"q_{mark}" for mark in _ACTIVE_MARKS).fill_null(0.0)


def _top_biosamples(bundle: Bundle, ccre_idx: pl.Series) -> pl.Series:
    """The ``biosample_id`` list of each cCRE in rank order; null outside a cCRE."""
    names = bundle.biosamples().select("biosample_idx", "biosample_id")
    ranked = (
        bundle.top_biosamples()
        .filter(pl.col("ccre_idx").is_in(ccre_idx.drop_nulls().unique().implode()))
        .join(names, on="biosample_idx", how="left")
        .sort("ccre_idx", "rank")
        .group_by("ccre_idx", maintain_order=True)
        .agg(pl.col("biosample_id").alias("top_biosamples"))
    )
    return ccre_idx.to_frame().join(ranked, on="ccre_idx", how="left", maintain_order="left")[
        "top_biosamples"
    ]


def _compartment(bundle: Bundle, variants: pl.DataFrame, groups: Sequence[str]) -> pl.Series:
    """The compartment at the base of each variant's ``pos``: "A", "B" or "mixed".

    Null where no group has a row there, and everywhere for a bundle without the table.
    """
    seen = np.zeros((2, variants.height), dtype=np.bool_)  # some group says A, says B
    table = bundle.compartments()
    if table is not None:
        one_base = np.ones(variants.height, dtype=np.int64)
        for group in groups:
            here = table.filter(group=group).sort("chrom", "start")
            rows = _overlapped(variants, here, one_base)
            hit = rows >= 0
            letters = here["compartment"].to_numpy()[rows[hit]]
            for i, letter in enumerate(("A", "B")):
                seen[i, hit] |= letters == letter
    a, b = (pl.lit(pl.Series(row)) for row in seen)
    return variants.select(
        pl.when(a & b)
        .then(pl.lit("mixed"))
        .when(a)
        .then(pl.lit("A"))
        .when(b)
        .then(pl.lit("B"))
        .cast(pl.String)
        .alias("compartment")
    )["compartment"]


def annotate_context(variants: pl.DataFrame, bundle: Bundle, groups: Sequence[str]) -> pl.DataFrame:
    """The ``M3_CONTEXT`` table: one row per variant, in the order of ``variants``.

    ``variants`` needs ``variant_id``, ``chrom``, ``pos`` and ``ref``. An unknown group
    is a ``BundleError``. ``top_biosamples`` is taken over the whole bundle, whatever
    the groups.
    """
    names = _without_redundant(bundle.resolve_groups(groups))
    located = _locate(variants, bundle.ccre())
    idx = located["ccre_idx"]
    biosamples = bundle.groups().filter(pl.col("group").is_in(names))["n_biosamples"].sum()
    return (
        pl.concat(
            [
                variants.select("variant_id"),
                located,
                _mark_values(bundle, idx, names, _MARKS),
            ],
            how="horizontal",
        )
        .with_columns(
            _ctx_active().alias("ctx_active"),
            _top_biosamples(bundle, idx),
            _compartment(bundle, variants, names),
            pl.lit(biosamples, dtype=pl.UInt32).alias("n_biosamples_in_group"),
        )
        .select(M3_CONTEXT)
    )


def _delta_se(a: NDArray[np.float64], f: NDArray[np.float64]) -> NDArray[np.float64]:
    """Delta-method standard error of ln(mean(a) / mean(f)) over the loci (last axis)."""
    u = a / a.mean(axis=-1, keepdims=True) - f / f.mean(axis=-1, keepdims=True)
    return u.std(axis=-1, ddof=1) / np.sqrt(a.shape[-1])


def _studentized(
    a: NDArray[np.float64], f: NDArray[np.float64], draws: NDArray[np.int64]
) -> tuple[float, float, NDArray[np.float64]] | None:
    """ln of the enrichment, its standard error and the replicates' studentized deviations.

    ``a`` and ``f`` are the numerator and denominator of each locus and ``draws`` the
    loci of each replicate. None for a group without a bound: the estimate or a
    replicate is not a positive number, the replicates do not differ, or the standard
    error of the estimate is zero.

    A replicate may have a zero standard error, as when every drawn locus has the same
    ratio. Its deviation is the limit of the quotient: minus infinity below the estimate,
    which never decides a maximum, plus infinity above it, and 0 at it.
    """
    if a.size < 2 or a.sum() <= 0 or f.sum() <= 0:
        return None
    a_drawn, f_drawn = a[draws], f[draws]
    # A positive numerator implies an active variant, so the denominator is positive too.
    if not np.all(a_drawn.sum(axis=1) > 0):
        return None
    log_point = float(np.log(a.sum() / f.sum()))
    logs = np.log(a_drawn.sum(axis=1) / f_drawn.sum(axis=1))
    se = float(_delta_se(a, f))
    if np.ptp(logs) <= _ZERO or se <= _ZERO:
        return None
    difference = logs - log_point
    se_drawn = _delta_se(a_drawn, f_drawn)
    limit = np.where(np.abs(difference) > _ZERO, np.copysign(np.inf, difference), 0.0)
    return log_point, se, np.divide(difference, se_drawn, out=limit, where=se_drawn > _ZERO)


def _quantile(values: NDArray[np.float64], level: float) -> float:
    """``np.quantile`` with its default interpolation, for values that may be infinite."""
    ordered = np.sort(values)
    position = level * (ordered.size - 1)
    below, above = ordered[int(np.floor(position))], ordered[int(np.ceil(position))]
    if below == above:
        return float(below)
    # Between a finite and an infinite value the quantile is the infinite one.
    if np.isinf(above):
        return float(above)
    if np.isinf(below):
        return float(below)
    return float(below + (above - below) * (position - np.floor(position)))


def _simultaneous_low(
    studentized: Sequence[tuple[float, float, NDArray[np.float64]] | None],
) -> list[float | None]:
    """Lower bounds that hold for all groups at once: a bootstrap-t maximum over them.

    One quantile of the largest studentized deviation of each replicate serves every
    group. The replicates of all groups must come from the same resampled loci. If that
    quantile is infinite the resamples give no bound, and every bound is 0.
    """
    deviations = [group[2] for group in studentized if group is not None]
    if not deviations:
        return [None] * len(studentized)
    critical = _quantile(np.max(deviations, axis=0), _SELECT_LEVEL)
    if np.isinf(critical):
        return [None if group is None else 0.0 for group in studentized]
    return [
        None if group is None else float(np.exp(group[0] - critical * group[1]))
        for group in studentized
    ]


def group_enrichment(
    bf: pl.DataFrame,
    bundle: Bundle,
    active: float = 0.5,
    n_boot: int = 2000,
    seed: int = 20270101,
) -> pl.DataFrame:
    """Enrichment of ``alpha_uniform`` on the active elements of each group but ``all``.

    The ratio of two means over loci: the posterior on variants whose ``ctx_active`` in
    the group is at least ``active``, and the fraction of such variants. A value is null
    where its denominator is zero.

    ``ci_low`` and ``ci_high`` are percentile intervals of each group on its own, the
    2.5% and 97.5% quantiles over resamples of the loci; they are not corrected for the
    number of groups. ``select_low`` is a one-sided 97.5% lower bound that holds for all
    groups at once (bootstrap-t maximum over the groups on the log scale; see
    ``_studentized`` for a replicate without spread). It is null for a group that has a
    replicate of zero or without an active variant, the same ratio in every replicate,
    or a zero standard error, and 0 for every other group if the critical value is
    infinite.

    ``bf`` is the ``m1_bf`` table. Without a ``ref`` column the reference allele is read
    from ``variant_id`` (``chr:pos:ref:alt``).
    """
    if "ref" not in bf.columns:
        bf = bf.with_columns(ref=pl.col("variant_id").str.split(":").list.get(2))
    # Sorted, so that the resamples do not depend on the row order.
    bf = bf.select(*_BF_KEYS, "ref").sort("locus_id", "variant_id")
    idx = _locate(bf, bundle.ccre())["ccre_idx"]
    locus_ids, locus = np.unique(bf["locus_id"].to_numpy(), return_inverse=True)
    n_loci = locus_ids.size
    size = np.bincount(locus, minlength=n_loci)
    alpha = bf["alpha_uniform"].to_numpy()
    rng = np.random.default_rng(seed)
    # The same resamples for every group. There is nothing to draw without a locus.
    draws = rng.integers(0, n_loci, size=(n_boot, n_loci)) if n_loci else None

    names = sorted(group for group in bundle.groups()["group"].to_list() if group != "all")
    estimates: list[tuple[float | None, float | None, float | None]] = []
    studentized: list[tuple[float, float, NDArray[np.float64]] | None] = []
    for group in names:
        values = _mark_values(bundle, idx, [group], _ACTIVE_MARKS)
        on = values.select(_ctx_active() >= active).to_series().to_numpy()
        posterior = np.bincount(locus, weights=alpha * on, minlength=n_loci).astype(np.float64)
        fraction = np.bincount(locus, weights=on, minlength=n_loci) / size
        enrichment = low = high = None
        bootstrap_t = None
        if draws is not None and fraction.sum() > 0:
            enrichment = float(posterior.sum() / fraction.sum())
            denominator = fraction[draws].sum(axis=1)
            kept = denominator > 0
            if kept.any():
                ratios = posterior[draws].sum(axis=1)[kept] / denominator[kept]
                low, high = (float(q) for q in np.quantile(ratios, _QUANTILES))
            bootstrap_t = _studentized(posterior, fraction, draws)
        estimates.append((enrichment, low, high))
        studentized.append(bootstrap_t)

    rows = [
        (group, *estimate, bound, n_loci)
        for group, estimate, bound in zip(
            names, estimates, _simultaneous_low(studentized), strict=True
        )
    ]
    return pl.DataFrame(rows, schema=_ENRICHMENT_SCHEMA, orient="row")


def choose_groups(
    cfg_groups: Sequence[str] | Literal["auto", "all"],
    enrichment: pl.DataFrame,
    bundle: Bundle,
) -> tuple[list[str], list[str]]:
    """The groups to use and the run-level flags.

    A list of names that contains ``all`` means ``all``.

    ``"auto"`` takes the group with the largest enrichment among those whose
    ``select_low`` is above 1 (of equal ones the first by name), and ``all`` if there
    is none or the table covers fewer than ``AUTO_MIN_LOCI`` loci. Selection uses
    ``select_low`` because the per-group interval would select a wrong group under the
    null at a rate that grows with the number of groups. ``run`` leaves the loci on
    ``HOLDOUT_CHROMS`` out of the table that ``"auto"`` chooses from.
    """
    if cfg_groups != "auto":
        return _without_redundant(bundle.resolve_groups(cfg_groups)), []
    above = enrichment.filter(
        (pl.col("n_loci") >= AUTO_MIN_LOCI) & (pl.col("select_low") > 1)
    ).sort("enrichment", "group", descending=[True, False])
    if above.is_empty():
        return ["all"], ["context_unresolved"]
    return [above["group"][0]], ["context_auto_selected"]


def inputs(ctx: RunContext) -> dict[str, Path]:
    """The files that the stage reads."""
    return {
        "m1_bf": ctx.path("m1_bf.parquet"),
        "m0_variants": ctx.path("m0_variants.parquet"),
        **identity_files(ctx.cfg.reference.bundle),
    }


def run(ctx: RunContext) -> StageRecord:
    """Write the three ``m3`` files and return the record, which the caller writes."""
    started = datetime.now(UTC)
    requested = ctx.cfg.context.groups
    bundle = Bundle(ctx.cfg.reference.bundle)
    if requested != "auto":
        bundle.resolve_groups(requested)  # a wrong name fails before any work
    input_hashes = {name: sha256_file(path) for name, path in inputs(ctx).items()}
    bf = ctx.read("m1_bf.parquet", _BF_KEYS)
    alleles = ctx.read("m0_variants.parquet", ("variant_id", "ref"))
    bf = bf.join(
        alleles.select("variant_id", "ref"), on="variant_id", how="left", maintain_order="left"
    )
    missing = bf["ref"].null_count()
    if missing:
        raise ValueError(f"m0_variants.parquet lacks {missing} variants of m1_bf.parquet")

    # The group that "auto" chooses defines annotations of every variant, so it is a fitted
    # quantity, and the hold-out chromosomes take no part in the choice.
    excluded = list(HOLDOUT_CHROMS) if requested == "auto" else []
    covered = bf.filter(~pl.col("chrom").is_in(excluded))
    enrichment = group_enrichment(covered, bundle, seed=ctx.cfg.runtime.seed)
    groups, flags = choose_groups(requested, enrichment, bundle)
    context = annotate_context(bf, bundle, groups)
    ctx.write(CONTEXT_OUTPUT, context, M3_CONTEXT)
    ctx.write(ENRICHMENT_OUTPUT, enrichment, tuple(_ENRICHMENT_SCHEMA))
    ctx.write_json(
        GROUPS_OUTPUT,
        {
            "requested": requested,
            "groups": groups,
            "flags": flags,
            # Which loci the enrichment table covers.
            "enrichment": {
                "excluded_chroms": excluded,
                "n_loci": covered["locus_id"].n_unique(),
                "n_loci_run": bf["locus_id"].n_unique(),
            },
        },
    )
    for flag in flags:
        ctx.log.info("%s: groups %s", flag, ", ".join(groups))
    return make_stage_record(
        STAGE,
        ctx.run_dir,
        input_hashes=input_hashes,
        config_hash=config_hash(ctx.cfg, SECTIONS),
        outputs=[CONTEXT_OUTPUT, ENRICHMENT_OUTPUT, GROUPS_OUTPUT],
        rows={CONTEXT_OUTPUT: context.height, ENRICHMENT_OUTPUT: enrichment.height},
        warnings=flags,
        started=started,
    )
