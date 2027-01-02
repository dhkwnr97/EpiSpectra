"""Bayes factors with the uniform-prior posterior, and pass 1, which selects the candidates.

Stage ``m1_bf`` needs M0 only. Stage ``m1_pass1`` also needs the local annotations of M3
and M4. With ``finemap.method: susie_rss`` pass 1 chooses the candidates of a locus from a
SuSiE fit under the local prior, and a locus whose LD matrix does not cover it takes the
single-signal path with the flag ``ld_missing``. A dry run reads no LD matrix and estimates
every locus by the single-signal rule.
"""

import hashlib
import json
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import polars as pl
from numpy.typing import NDArray

from epispectra.bundle.manifest import identity_files
from epispectra.bundle.reader import Bundle
from epispectra.config import Config, FinemapConfig, SequenceConfig, config_hash
from epispectra.core.abf import TraitType, default_w, log_abf
from epispectra.core.candidates import coverage_for_budget, excluded_mass_bound, select_candidates
from epispectra.core.posterior import log_posterior, prior_score
from epispectra.core.theta import LOCAL, Theta
from epispectra.m0.harmonize import count_strand_flipped
from epispectra.m1.loci import LOCI_COLUMNS, assign_variants, define_loci
from epispectra.m1.susie_path import (
    AlignedLocus,
    LdCoverageError,
    fit_locus,
    hash_inputs,
    ld_inputs,
    load_aligned,
    locus_sample_size,
)
from epispectra.pipeline import RunContext, UsageError
from epispectra.provenance import StageRecord, make_stage_record, sha256_file
from epispectra.schemas import M0_VARIANTS, M1_LOCI, M1_VARIANTS

STAGE = "m1_bf"
SECTIONS = ("input", "loci", "finemap")
LOCI_OUTPUT = "m1_loci_def.parquet"
BF_OUTPUT = "m1_bf.parquet"
BF_COLUMNS: tuple[str, ...] = ("locus_id", "variant_id", "chrom", "pos", "log_bf", "alpha_uniform")

PASS1_STAGE = "m1_pass1"
PASS1_SECTIONS = ("sequence",)
VARIANTS_OUTPUT = "m1_variants.parquet"
PASS1_LOCI_OUTPUT = "m1_loci.parquet"
# A locus whose excluded_mass_bound is above this gets the flag ``coverage_low``.
COVERAGE_LOW = 0.05
# Loads the aligned LD matrix of a locus, given its rows in the window table; None for a
# locus that takes the single-signal path.
LdLoader = Callable[[str, slice], AlignedLocus | None]


def resolve_w(cfg: FinemapConfig, trait_type: TraitType) -> float:
    """The prior effect variance W: the configured one, or the default of the trait type."""
    return default_w(trait_type) if cfg.w == "auto" else cfg.w


def compute_bf(assigned: pl.DataFrame, w: float) -> pl.DataFrame:
    """``log_bf`` of each variant and its posterior under a uniform prior within its locus.

    ``assigned`` is the output of ``assign_variants``; its row order is kept.
    """
    log_bf = log_abf(assigned["z"].to_numpy(), assigned["v"].to_numpy(), w)
    alpha = np.zeros(assigned.height)
    loci = assigned.select("locus_id").with_row_index("row").group_by("locus_id").agg("row")
    for group in loci["row"]:
        rows = group.to_numpy()
        log_alpha, _ = log_posterior(log_bf[rows], np.zeros(rows.size))
        alpha[rows] = np.exp(log_alpha)
    return assigned.select("locus_id", "variant_id", "chrom", "pos").with_columns(
        pl.Series("log_bf", log_bf, dtype=pl.Float64),
        pl.Series("alpha_uniform", alpha, dtype=pl.Float64),
    )


def inputs(ctx: RunContext) -> dict[str, Path]:
    """The files that the stage reads."""
    return {"m0_variants": ctx.path("m0_variants.parquet")}


def run_bf(ctx: RunContext) -> StageRecord:
    """Write ``m1_loci_def.parquet`` and ``m1_bf.parquet`` and return the record."""
    if ctx.cfg.finemap.method == "susie_rss" and ctx.cfg.finemap.ld_dir is None:
        raise RuntimeError(
            'finemap.method "susie_rss" needs finemap.ld_dir, the directory of the LD matrices, '
            "and R with the package susieR"
        )
    started = datetime.now(UTC)
    input_hashes = {name: sha256_file(path) for name, path in inputs(ctx).items()}
    variants = ctx.read("m0_variants.parquet", M0_VARIANTS)
    loci = define_loci(variants, ctx.cfg.loci)
    w = resolve_w(ctx.cfg.finemap, ctx.cfg.input.trait_type)
    bf = compute_bf(assign_variants(variants, loci), w)
    ctx.write(LOCI_OUTPUT, loci, LOCI_COLUMNS)
    ctx.write(BF_OUTPUT, bf, BF_COLUMNS)
    warnings: list[str] = []
    if "kept" not in loci["status"].to_list():
        warnings.append("no locus at the configured threshold")
        ctx.log.info(warnings[0])
    return make_stage_record(
        STAGE,
        ctx.run_dir,
        input_hashes=input_hashes,
        config_hash=config_hash(ctx.cfg, SECTIONS),
        outputs=[LOCI_OUTPUT, BF_OUTPUT],
        rows={LOCI_OUTPUT: loci.height, BF_OUTPUT: bf.height},
        warnings=warnings,
        started=started,
    )


def locus_slices(table: pl.DataFrame) -> dict[str, slice]:
    """The rows of each locus, in table order; the rows of a locus must be consecutive."""
    runs = table.select(pl.col("locus_id").rle().struct.unnest())
    slices: dict[str, slice] = {}
    start = 0
    for length, locus_id in runs.select("len", "value").iter_rows():
        if locus_id in slices:
            raise ValueError(f"the rows of locus {locus_id} are not consecutive")
        slices[locus_id] = slice(start, start + length)
        start += length
    return slices


def mass_outside(alpha: NDArray[np.float64], is_candidate: NDArray[np.bool_]) -> float:
    """The posterior mass of one locus that its candidates leave out; 0 if all are candidates."""
    if is_candidate.all():
        return 0.0
    return max(0.0, 1.0 - float(alpha[is_candidate].sum()))


def with_local(variants: pl.DataFrame, local: pl.DataFrame) -> pl.DataFrame:
    """Add the ``LOCAL`` annotations to ``variants`` by ``variant_id``, as Float64."""
    joined = variants.join(
        local.select("variant_id", pl.col(LOCAL).cast(pl.Float64)),
        on="variant_id",
        how="left",
        validate="m:1",
        maintain_order="left",
    )
    missing = joined.select(pl.any_horizontal(pl.col(LOCAL).is_null()).sum()).item()
    if missing:
        raise ValueError(f"the local annotations lack {missing} variants")
    return joined


def read_local(ctx: RunContext) -> pl.DataFrame:
    """``variant_id`` and the ``LOCAL`` annotations, from the M3 and M4 tables of the run."""
    context = ctx.read("m3_context.parquet", ("variant_id", "ctx_active"))
    links = ctx.read("m4_variant.parquet", ("variant_id", "e2g_linked", "coding_splice"))
    return join_local(context, links)


def join_local(context: pl.DataFrame, links: pl.DataFrame) -> pl.DataFrame:
    """``variant_id`` and the ``LOCAL`` annotations of the ``m3_context`` and ``m4_variant``
    tables, in the order of ``context``."""
    return context.select("variant_id", "ctx_active").join(
        links.select("variant_id", "e2g_linked", "coding_splice"),
        on="variant_id",
        how="left",
        maintain_order="left",
    )


def _picks(
    slices: dict[str, slice],
    log_bf: NDArray[np.float64],
    a: NDArray[np.float64],
    weights: NDArray[np.float64],
    alpha: NDArray[np.float64],
    susie: LdLoader | None,
    warnings: list[str] | None,
) -> tuple[dict[str, tuple[NDArray[np.int64], NDArray[np.float64]]], set[str]]:
    """Of each locus, what its candidates are chosen from: rows of the window table and
    their posterior, with one row for each effect of a SuSiE fit. The second value names
    the loci that ``susie`` has no LD matrix for."""
    picks: dict[str, tuple[NDArray[np.int64], NDArray[np.float64]]] = {}
    missing: set[str] = set()
    for locus_id, rows in slices.items():
        at = np.arange(rows.start, rows.stop)
        aligned = None if susie is None else susie(locus_id, rows)
        if aligned is None:
            picks[locus_id] = at, alpha[rows]
            if susie is not None:
                missing.add(locus_id)
            continue
        at = at[aligned.rows]
        score = prior_score(a[at], weights)
        fit = fit_locus(aligned, score, locus_id)
        if not fit.converged and warnings is not None:
            warnings.append(f"locus {locus_id}: susie_rss did not converge in pass 1")
        if fit.keep.any():
            picks[locus_id] = at, np.exp(fit.log_alpha[fit.keep])
        else:
            picks[locus_id] = at, np.exp(log_posterior(log_bf[at], score)[0])
    return picks, missing


def pass1(
    bf: pl.DataFrame,
    local: pl.DataFrame,
    theta: Theta,
    seq: SequenceConfig,
    loci: pl.DataFrame,
    *,
    susie: LdLoader | None = None,
    warnings: list[str] | None = None,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """The ``M1_VARIANTS`` and ``M1_LOCI`` tables: first posterior and candidates.

    ``alpha_pass1`` uses the local weights of ``theta`` only. ``local`` holds
    ``variant_id`` and the local annotations, ``loci`` is the ``m1_loci_def`` table, of
    which the kept loci are used. Variants stay in the order of ``bf``.

    The candidates depend on ``alpha_pass1``, the coverage, the cap per locus and
    ``max_lookups``, and not on the backend, so that an offline run and a lookup run of
    the same input have the same candidates. ``ValueError`` of ``coverage_for_budget``
    for a budget below one variant per locus is therefore raised with the backend
    "none" too. Only the lookup weight sum in ``excluded_mass_bound`` depends on the
    backend: it is 0 with "none".

    With scope "all" every variant is a candidate; more variants than ``max_lookups`` are
    a ``ValueError`` unless the backend is "none".

    With ``susie``, a locus that it gives an LD matrix for is fitted with SuSiE under the
    local prior. Its candidates are the union of the credible sets of its effects at the
    candidate coverage, or, when no effect is found, chosen as on the single-signal path;
    variants that the LD matrix does not cover are never among them. A locus that it gives
    None for gets the flag ``ld_missing``. ``alpha_pass1`` is the single-signal posterior on
    both paths. ``warnings`` collects the fits that did not converge.
    """
    kept = loci.filter(pl.col("status") == "kept")
    slices = locus_slices(bf)
    if set(slices) != set(kept["locus_id"]):
        raise ValueError("the loci of the Bayes factor table are not the kept loci")
    take_all = seq.scope == "all"
    if take_all and seq.backend != "none" and bf.height > seq.max_lookups:
        raise ValueError(
            f'sequence.scope "all" needs {bf.height} lookups, max_lookups is {seq.max_lookups}: '
            'raise max_lookups or set scope to "candidates"'
        )

    a = with_local(bf.select("variant_id"), local).select(LOCAL).to_numpy()
    weights = theta.vector(LOCAL)
    log_bf = bf["log_bf"].to_numpy()
    uniform = bf["alpha_uniform"].to_numpy()
    alpha = np.zeros(bf.height)
    for rows in slices.values():
        alpha[rows] = np.exp(log_posterior(log_bf[rows], prior_score(a[rows], weights))[0])

    picks, missing = _picks(slices, log_bf, a, weights, alpha, susie, warnings)

    chosen = np.zeros(bf.height, dtype=np.bool_)
    coverage, lowered = 1.0, False
    if take_all:
        for at, _ in picks.values():
            chosen[at] = True
    else:
        cap = seq.max_candidates_per_locus
        coverage = coverage_for_budget(
            [values for _, values in picks.values()], seq.candidate_coverage, cap, seq.max_lookups
        )
        lowered = coverage < seq.candidate_coverage
        for at, values in picks.values():
            chosen[at] = select_candidates(values, coverage, cap)

    r = 0.0 if seq.backend == "none" else theta.lookup_sum()
    order = [slices[locus_id] for locus_id in kept["locus_id"]]
    bounds = [
        excluded_mass_bound(
            max(mass_outside(row, chosen[at]) for row in np.atleast_2d(values)), r
        )
        for at, values in (picks[locus_id] for locus_id in kept["locus_id"])
    ]
    flags = [
        ["coverage_low"] * (bound > COVERAGE_LOW)
        + ["coverage_lowered"] * lowered
        + ["ld_missing"] * (locus_id in missing)
        for locus_id, bound in zip(kept["locus_id"], bounds, strict=True)
    ]
    variant_table = bf.with_columns(
        pl.Series("alpha_pass1", alpha, dtype=pl.Float64),
        pl.Series("is_candidate", chosen, dtype=pl.Boolean),
    ).select(M1_VARIANTS)
    locus_table = kept.with_columns(
        pl.Series("n_variants", [rows.stop - rows.start for rows in order], dtype=pl.UInt32),
        pl.Series("n_candidates", [int(chosen[rows].sum()) for rows in order], dtype=pl.UInt32),
        pl.lit(coverage, dtype=pl.Float64).alias("coverage"),
        pl.Series("excluded_mass_bound", bounds, dtype=pl.Float64),
        pl.Series(
            "uniform_mass_outside",
            [mass_outside(uniform[rows], chosen[rows]) for rows in order],
            dtype=pl.Float64,
        ),
        pl.Series("flags", flags, dtype=pl.List(pl.String)),
    ).select(M1_LOCI)
    return variant_table, locus_table


def window_statistics(m1_rows: pl.DataFrame, m0: pl.DataFrame) -> pl.DataFrame:
    """What SuSiE needs of the variants of a window table, in its order."""
    return m1_rows.select("variant_id").join(
        m0.select("variant_id", "z", "ea_is_alt", "n", "flags"),
        on="variant_id",
        how="left",
        validate="1:1",
        maintain_order="left",
    )


def ld_loader(ctx: RunContext, window: pl.DataFrame, loci: pl.DataFrame, problems: list[str]) -> LdLoader:
    """The loader of the LD matrices of a run. ``window`` is ``window_statistics`` of all
    loci and ``loci`` holds their ``locus_id`` and ``lead_variant``. A locus that its LD
    file does not cover is logged, added to ``problems`` and given None.
    """
    ld_dir = ctx.cfg.finemap.ld_dir
    assert ld_dir is not None  # checked before the run
    leads = dict(loci.select("locus_id", "lead_variant").iter_rows())

    def load(locus_id: str, rows: slice) -> AlignedLocus | None:
        try:
            return load_aligned(
                ld_dir, locus_id, window[rows], leads[locus_id], ctx.cfg.input.n_total
            )
        except LdCoverageError as error:
            problem = f"locus {locus_id}: not covered by its LD file, {error}"
            ctx.log.warning("%s", problem)
            problems.append(problem)
            return None

    return load


def _check_sample_sizes(window: pl.DataFrame, slices: dict[str, slice], n_total: float | None) -> None:
    for locus_id, rows in slices.items():
        if locus_sample_size(window[rows]["n"], n_total) is None:
            raise UsageError(
                f'finemap.method "susie_rss" needs a sample size: locus {locus_id} has none, '
                "give input.n_total (the total of cases and controls) or a column of n"
            )


def _warn_of_mixed_strands(ctx: RunContext, m0: pl.DataFrame, warnings: list[str]) -> None:
    """With LD the sign of z matters, and M0 cannot check it for a palindromic variant."""
    flipped = count_strand_flipped(m0)
    if not flipped:
        return
    warning = (
        f"{flipped} variants of the run matched the reference only on the other strand. "
        "The sign of palindromic variants can be wrong in a file with mixed strands; "
        "see ld_z_lambda."
    )
    ctx.log.warning("%s: %s", PASS1_STAGE, warning)
    warnings.append(warning)


def made_by_dry_run(ctx: RunContext) -> bool:
    """Whether the record of pass 1 says that a dry run of the susie_rss path made it."""
    path = ctx.path(f"stages/{PASS1_STAGE}.json")
    try:
        return bool(json.loads(path.read_text(encoding="utf-8"))["counts"].get("dry_run"))
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return False


def pass1_inputs(ctx: RunContext) -> dict[str, Path]:
    """The files that pass 1 depends on."""
    files = {
        "m1_bf": ctx.path(BF_OUTPUT),
        "m1_loci_def": ctx.path(LOCI_OUTPUT),
        "m0_variants": ctx.path("m0_variants.parquet"),
        "m3_context": ctx.path("m3_context.parquet"),
        "m4_variant": ctx.path("m4_variant.parquet"),
        **identity_files(ctx.cfg.reference.bundle),
    }
    cfg = ctx.cfg.finemap
    if cfg.method == "susie_rss" and cfg.ld_dir is not None and ctx.path(LOCI_OUTPUT).is_file():
        loci = pl.read_parquet(ctx.path(LOCI_OUTPUT), glob=False)
        loci = loci.filter(pl.col("status") == "kept")
        files |= ld_inputs(cfg.ld_dir, loci["locus_id"].to_list())
    return files


def _pass1_hash(cfg: Config, dry_run: bool) -> str:
    """The config hash of the record of pass 1.

    A dry run of the susie_rss path estimates the candidates without the LD matrices. Its
    record gets another hash, so that ``--resume`` does not take it for that of a run.
    """
    digest = config_hash(cfg, PASS1_SECTIONS)
    if cfg.finemap.method != "susie_rss" or not dry_run:
        return digest
    return hashlib.sha256(f"{digest}:dry_run".encode()).hexdigest()


def run_pass1(ctx: RunContext) -> StageRecord:
    """Write ``m1_variants.parquet`` and ``m1_loci.parquet`` and return the record.

    The weights are the frozen ones of the bundle, whatever ``prior.mode`` is.
    """
    started = datetime.now(UTC)
    input_hashes = hash_inputs(pass1_inputs(ctx))
    bf = ctx.read(BF_OUTPUT, BF_COLUMNS)
    definitions = ctx.read(LOCI_OUTPUT, LOCI_COLUMNS)
    warnings: list[str] = []
    susie, counts = None, dict[str, int]()
    if ctx.cfg.finemap.method == "susie_rss":
        m0 = ctx.read("m0_variants.parquet", M0_VARIANTS)
        _warn_of_mixed_strands(ctx, m0, warnings)
        window = window_statistics(bf, m0)
        _check_sample_sizes(window, locus_slices(bf), ctx.cfg.input.n_total)
        if ctx.dry_run:
            counts["dry_run"] = 1
        else:
            susie = ld_loader(ctx, window, definitions, warnings)
    variants, loci = pass1(
        bf,
        read_local(ctx),
        Bundle(ctx.cfg.reference.bundle).theta_frozen(),
        ctx.cfg.sequence,
        definitions,
        susie=susie,
        warnings=warnings,
    )
    ctx.write(VARIANTS_OUTPUT, variants, M1_VARIANTS)
    ctx.write(PASS1_LOCI_OUTPUT, loci, M1_LOCI)
    return make_stage_record(
        PASS1_STAGE,
        ctx.run_dir,
        input_hashes=input_hashes,
        config_hash=_pass1_hash(ctx.cfg, ctx.dry_run),
        outputs=[VARIANTS_OUTPUT, PASS1_LOCI_OUTPUT],
        rows={VARIANTS_OUTPUT: variants.height, PASS1_LOCI_OUTPUT: loci.height},
        warnings=warnings,
        started=started,
        counts=counts,
    )
