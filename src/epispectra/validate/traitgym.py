"""V1: how well the prior alone ranks the matched sets of TraitGym complex traits (A4).

A positive is a variant with a high fine-mapping PIP, so the GWAS likelihood is not used:
the scores are the prior scores. The annotations come from the functions of the pipeline
stages, for the group "all". Nothing per variant is written.
"""

import logging
import math
import sys
import time
from collections.abc import Collection, Generator, Mapping
from contextlib import contextmanager
from pathlib import Path

import polars as pl

from epispectra.bundle.reader import Bundle
from epispectra.config import Config, load_config
from epispectra.core.posterior import prior_score
from epispectra.core.theta import ANNOTATIONS, LOCAL, Theta
from epispectra.m1.finemap import join_local
from epispectra.m2 import lookup
from epispectra.m2.backend import SequenceBackend
from epispectra.m2.cache import LookupCache
from epispectra.m2.lookup import LookupProgress, run_lookup, run_transform, track_in_context
from epispectra.m2.transform import AgTransform, load_ag_transform
from epispectra.m3.context import annotate_context
from epispectra.m4.links import annotate_links
from epispectra.m5.integrate import assemble_annotations
from epispectra.panel.traits import HOLDOUT_CHROMS, VAL_CHROMS
from epispectra.pipeline import UsageError
from epispectra.provenance import RedactingFormatter
from epispectra.validate.metrics import cluster_bootstrap, weighted_auprc_by_chrom
from epispectra.validate.report import InputLoader, ItemResult

# The group of a run with ``context.groups: all``: the sets are of many traits.
GROUPS = ("all",)
_COLUMNS = ("variant_id", "chrom", "pos", "ref", "alt", "label", "match_group")
_FILE_COLUMNS = _COLUMNS[1:]  # the ID is built from four of them
N_BOOT = 2000
SEED = 20270101
_MARGIN = -0.02  # A4: the lower end of the difference to AlphaGenome alone is above it
_MAX_DROPPED = 0.05  # share of the replicates
_MAX_WITHOUT_SCORE = 0.05  # share of the variants of the validation chromosomes
# The rows of the table that mean nothing without a score of the backend.
_BACKEND_ROWS = ("ag_raw", "ag_impact", "ag_x_ctx", "diff", "diff_no_interaction")
_CRITERION = "lower 95% end of AUPRC(prior) - AUPRC(AlphaGenome alone) above -0.02"

_LOG = logging.getLogger("epispectra.validate.v1")


def _require_columns(columns: Collection[str], path: Path) -> None:
    missing = [name for name in _FILE_COLUMNS if name not in columns]
    if missing:
        noun = "column" if len(missing) == 1 else "columns"
        raise ValueError(f"{path.name} lacks the {noun} {', '.join(missing)}")


def check_traitgym_columns(path: Path) -> None:
    """A ``ValueError`` that names the columns the file lacks; no row of it is read."""
    _require_columns(pl.scan_parquet(path, glob=False).collect_schema().names(), path)


def load_traitgym(path: Path, loader: InputLoader | None = None) -> pl.DataFrame:
    """``variant_id``, ``chrom``, ``pos``, ``ref``, ``alt``, ``label``, ``match_group``.

    ``path`` is ``complex_traits_matched_9/test.parquet``. It is read through ``loader``,
    without one with chr8 and chr22 dropped. ``chrom`` gets the ``chr`` prefix, ``label``
    becomes 0 or 1 and ``match_group`` is ``<chrom>|<label in the file>``, so that a
    label that repeats on another chromosome is another group.
    """
    table = (loader or InputLoader()).table(path)
    _require_columns(table.columns, path)
    empty = [name for name in _FILE_COLUMNS if table[name].null_count()]
    if empty:
        raise ValueError(f"{path.name} has empty values in {', '.join(empty)}")
    bare = pl.col("chrom").cast(pl.String).str.strip_prefix("chr")
    return (
        table.with_columns(chrom=pl.lit("chr") + bare)
        .with_columns(
            variant_id=pl.format("{}:{}:{}:{}", "chrom", "pos", "ref", "alt"),
            label=pl.col("label").cast(pl.Int8),
            match_group=pl.format("{}|{}", "chrom", "match_group"),
        )
        .select(_COLUMNS)
    )


def traitgym_summary(variants: pl.DataFrame) -> pl.DataFrame:
    """``key`` and ``value``: the size of the frame of ``load_traitgym`` and of its sets."""
    sizes = variants.group_by("match_group").len()["len"]
    labels = variants.select(
        "chrom", label=pl.col("match_group").str.splitn("|", 2).struct.field("field_1")
    )
    repeated = labels.group_by("label").agg(pl.col("chrom").n_unique()).filter(pl.col("chrom") > 1)
    rows = {
        "rows": variants.height,
        "match groups": sizes.len(),
        "positives": int(variants["label"].sum()),
        "smallest group size": sizes.min(),
        "median group size": sizes.median(),
        "largest group size": sizes.max(),
        "original match_group labels on more than one chromosome": repeated.height,
        "rows whose variant is in another row": int(variants["variant_id"].is_duplicated().sum()),
    }
    return pl.DataFrame(
        {"key": list(rows), "value": [_number(value) for value in rows.values()]},
        schema={"key": pl.String, "value": pl.Float64},
    )


def _number(value: object) -> float | None:
    return float(value) if isinstance(value, int | float) else None


def _log_progress(at: LookupProgress) -> None:
    _LOG.info("v1: %d of %d variants have a result, %d failed, %d not in backend", *at)


def score_traitgym(
    variants: pl.DataFrame,
    bundle: Bundle,
    backend: SequenceBackend,
    cache: LookupCache,
    theta: Theta,
    transform: AgTransform,
) -> pl.DataFrame:
    """``variants`` with the annotations, the scores and what the lookups gave.

    Added columns: the five annotations, ``prior_score``, ``local_score`` (the three
    local weights), ``prior_score_no_interaction`` (the weight of ``ag_x_ctx`` set to 0),
    ``ag_raw`` (the raw score behind ``ag_impact``; a variant without one gets the
    smallest one observed, so that it ranks last), ``backend_missing`` and ``status``
    (of the lookup). Every variant is its own unit for the lookups: without a score both
    lookup annotations are 0, not a median over other variants.
    """
    tracks = backend.track_table()
    unique = _unique(variants)
    result = run_lookup(
        unique,
        backend,
        cache,
        transform,
        track_in_context(tracks, bundle, GROUPS),
        sleep=time.sleep,  # looked up now, not when run_lookup was defined
        store_context=False,  # as in a run with the group "all"
        on_batch=_log_progress,
        on_misfit=lambda text: _LOG.warning("v1: %s", text),
    )
    return score_without_lookup(variants, bundle, theta, result.variant)


def _unique(variants: pl.DataFrame) -> pl.DataFrame:
    """One row for each variant: a control may be in several matched sets."""
    return variants.select("variant_id", "chrom", "pos", "ref").unique(
        "variant_id", keep="first", maintain_order=True
    )


def score_without_lookup(
    variants: pl.DataFrame, bundle: Bundle, theta: Theta, m2_variant: pl.DataFrame | None = None
) -> pl.DataFrame:
    """The columns of ``score_traitgym`` from an ``m2_variant`` table that is at hand.

    Without one, as without a backend, no variant has a score.
    """
    unique = _unique(variants)
    context = annotate_context(unique, bundle, GROUPS)
    links = annotate_links(unique, bundle, GROUPS)[1]
    # The stages fill a missing score with the median of its locus: each variant is one.
    annot = assemble_annotations(
        unique.with_columns(locus_id=pl.col("variant_id")), join_local(context, links), m2_variant
    )
    a = annot.select(ANNOTATIONS).to_numpy()
    weights = theta.vector()
    without = weights.copy()
    without[ANNOTATIONS.index("ag_x_ctx")] = 0.0

    if m2_variant is None:
        raw = pl.lit(None, dtype=pl.Float64)
        status = pl.lit(None, dtype=pl.String)
        table = annot
    else:
        table = annot.join(
            m2_variant.select("variant_id", "avi", "status"),
            on="variant_id",
            how="left",
            validate="1:1",
            maintain_order="left",
        )
        raw = pl.col("avi")
        status = pl.col("status")
    scored = table.with_columns(ag_raw=raw, status=status).with_columns(
        pl.Series("prior_score", prior_score(a, weights)),
        pl.Series("local_score", prior_score(a[:, : len(LOCAL)], theta.vector(LOCAL))),
        pl.Series("prior_score_no_interaction", prior_score(a, without)),
    )
    # Ties at the bottom; 0 if no variant has a score.
    scored = scored.with_columns(pl.col("ag_raw").fill_null(pl.col("ag_raw").min()).fill_null(0.0))
    return variants.join(
        scored.select(
            "variant_id",
            *ANNOTATIONS,
            "prior_score",
            "local_score",
            "prior_score_no_interaction",
            "ag_raw",
            "backend_missing",
            "status",
        ),
        on="variant_id",
        how="left",
        validate="m:1",
        maintain_order="left",
    )


def v1_table(
    scored: pl.DataFrame, chroms: Collection[str], n_boot: int = 2000, seed: int = 20270101
) -> pl.DataFrame:
    """AUPRC of every score on the rows of ``chroms``, averaged over the chromosomes.

    One row for each score, then ``diff`` and ``diff_no_interaction`` (the prior score
    minus ``ag_raw``, both in the same replicate) and ``random``. The intervals resample
    ``match_group``; ``n_dropped`` counts the replicates without a value.
    """
    part = scored.filter(pl.col("chrom").is_in(list(chroms)))
    n_pos, n_total = int(part["label"].sum()), part.height
    scores = ("prior_score", "ag_raw", "local_score", *ANNOTATIONS, "prior_score_no_interaction")
    rows: list[tuple[str, float | None, float | None, float | None, int, int, int | None]] = []

    def add(name: str, *columns: str) -> None:
        def stat(frame: pl.DataFrame) -> float:
            values = [weighted_auprc_by_chrom(frame, column) for column in columns]
            return values[0] - values[1] if len(values) == 2 else values[0]

        found = cluster_bootstrap(part, stat, "match_group", n_boot, seed)
        point, low, high = (None if math.isnan(value) else value for value in found)
        rows.append((name, point, low, high, n_pos, n_total, found.n_dropped))

    for name in scores:
        add(name, name)
    add("diff", "prior_score", "ag_raw")
    add("diff_no_interaction", "prior_score_no_interaction", "ag_raw")
    random = n_pos / n_total if n_total else None
    rows.append(("random", random, None, None, n_pos, n_total, None))
    schema = {
        "name": pl.String,
        "auprc": pl.Float64,
        "ci_low": pl.Float64,
        "ci_high": pl.Float64,
        "n_pos": pl.Int64,
        "n_total": pl.Int64,
        "n_dropped": pl.Int64,
    }
    return pl.DataFrame(rows, schema=schema, orient="row")


def a4_entry(
    table: pl.DataFrame, without: tuple[int, int], n_total: int, n_boot: int
) -> dict[str, object]:
    """The verdict of A4 from the table of the validation chromosomes.

    ``without`` is the number of positives and of controls there that have no score of
    the backend, ``n_total`` the number of variants.
    """
    row = table.row(by_predicate=pl.col("name") == "diff", named=True)
    low, dropped = row["ci_low"], row["n_dropped"]
    missing = sum(without)
    verdict, reason = "not evaluable", None
    if missing == n_total:
        reason = "no variant has a backend score"
    elif missing > _MAX_WITHOUT_SCORE * n_total:
        reason = (
            f"{missing} of {n_total} variants on the validation chromosomes have no score "
            f"({without[0]} positives, {without[1]} controls), more than {_MAX_WITHOUT_SCORE:.0%}"
        )
    elif dropped > _MAX_DROPPED * n_boot:
        reason = f"{dropped} of {n_boot} replicates were dropped, more than {_MAX_DROPPED:.0%}"
    elif low is None:
        reason = "the difference has no interval"
    else:
        verdict = "pass" if low > _MARGIN else "fail"
    entry: dict[str, object] = {"criterion": _CRITERION, "verdict": verdict}
    entry |= {"variants with a score": n_total - missing, "variants": n_total}
    if reason is not None:
        return entry | {"reason": reason}
    return entry | {
        "diff": row["auprc"],
        "ci_low": low,
        "ci_high": row["ci_high"],
        "replicates dropped": dropped,
    }


@contextmanager
def _logging_to_stderr() -> Generator[None]:
    """The progress of the lookups on stderr, with the API key redacted."""
    handler = logging.StreamHandler(sys.stderr)
    # It removes the key of the environment by itself.
    handler.setFormatter(RedactingFormatter("%(asctime)s %(levelname)s %(message)s"))
    level = _LOG.level
    _LOG.addHandler(handler)
    _LOG.setLevel(logging.INFO)
    try:
        yield
    finally:
        _LOG.removeHandler(handler)
        _LOG.setLevel(level)


def _backend(cfg: Config) -> tuple[SequenceBackend | None, str | None]:
    """The backend of the run config, as stage m2_lookup makes it, or why there is none."""
    try:
        backend = lookup.make_backend(cfg)
    except UsageError as error:
        return None, str(error)
    return backend, None if backend is not None else 'sequence.backend is "none"'


def _score(
    variants: pl.DataFrame,
    bundle: Bundle,
    cfg: Config,
    backend: SequenceBackend,
    theta: Theta,
) -> tuple[pl.DataFrame, AgTransform]:
    """``score_traitgym`` with the transform and the cache of a run of ``cfg``."""
    transform = run_transform(load_ag_transform(bundle), cfg.prior.ag_source, variants.height)
    path = cfg.runtime.cache_dir / lookup.CACHE_FILE
    cache = LookupCache(path, backend.name, backend.model_version, backend.track_table().hash())
    try:
        with _logging_to_stderr():
            scored = score_traitgym(variants, bundle, backend, cache, theta, transform)
    finally:
        cache.close()
    return scored, transform


def _table(
    scored: pl.DataFrame, chroms: Collection[str]
) -> tuple[pl.DataFrame, tuple[int, int], int]:
    """``v1_table`` with the counts of the variants without a score, those counts and
    the number of variants of ``chroms``.

    The counts are of positives and of controls. Without any score the rows of
    ``_BACKEND_ROWS`` are empty.
    """
    table = v1_table(scored, chroms, N_BOOT, SEED)
    part = scored.filter(pl.col("chrom").is_in(list(chroms)))
    labels = part.filter("backend_missing")["label"]
    without = (int((labels == 1).sum()), int((labels == 0).sum()))
    if sum(without) == part.height:
        gone = pl.col("name").is_in(_BACKEND_ROWS)
        table = table.with_columns(
            pl.when(~gone).then(name).alias(name)
            for name in ("auprc", "ci_low", "ci_high", "n_dropped")
        )
    table = table.with_columns(
        positives_without_score=pl.lit(without[0]), controls_without_score=pl.lit(without[1])
    )
    return table, without, part.height


def _notes(values: dict[str, object]) -> pl.DataFrame:
    rows = {key: "" if value is None else str(value) for key, value in values.items()}
    return pl.DataFrame({"key": list(rows), "value": list(rows.values())})


def run_v1(
    traitgym: Path,
    config: Path,
    loader: InputLoader,
    theta: Theta,
    bundle_notes: Mapping[str, str],
) -> ItemResult:
    """V1 on the TraitGym file with the bundle, backend and cache of the run config.

    ``bundle_notes`` are notes about the files of the bundle and the pre-registered ones.
    """
    cfg = load_config(config)
    bundle = Bundle(cfg.reference.bundle)
    variants = load_traitgym(traitgym, loader)
    backend, why = _backend(cfg)
    transform = None
    if backend is None:
        scored = score_without_lookup(variants, bundle, theta)
    else:
        scored, transform = _score(variants, bundle, cfg, backend, theta)

    table, without, n_total = _table(scored, VAL_CHROMS)
    sections = {"v1_auprc": table}
    if loader.holdout:
        sections["v1_auprc_holdout"] = _table(scored, HOLDOUT_CHROMS)[0]

    summary = {
        key: None if value is None else f"{value:g}"
        for key, value in traitgym_summary(variants).iter_rows()
    }
    notes: dict[str, object] = {
        **summary,
        "context groups": ", ".join(GROUPS),
        "GWAS likelihood": "not used",
        "weights": theta.version,
        "bundle version": bundle.version,
        **bundle_notes,
        "backend": "none" if backend is None else backend.name,
        "model version": None if backend is None else backend.model_version,
        "ag_source": None if transform is None else transform.source,
        "transform version": None if transform is None else transform.version,
        "validation chromosomes: positives without a score": without[0],
        "validation chromosomes: controls without a score": without[1],
        "variants that the backend does not have": int(
            (scored["status"] == "not_in_backend").sum()
        ),
        "variants with a failed lookup": int((scored["status"] == "error").sum()),
        "bootstrap replicates": N_BOOT,
        "seed": SEED,
    }
    if why is not None:
        notes["why there is no backend"] = why
    sections["v1_notes"] = _notes(notes)
    return ItemResult(
        sections=sections,
        acceptance={"A4": a4_entry(table, without, n_total, N_BOOT)},
        ag_output=bool((~scored["backend_missing"]).any()),
    )
