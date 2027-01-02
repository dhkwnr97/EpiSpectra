"""The scores of the candidates, from the cache, else from a backend: stage ``m2_lookup``.

A backend gives every track of a variant, which is too much to keep for all of them.
Each result is put into the cache and reduced at once to the score behind
``ag_impact`` and to the tracks that later stages read, so that the score arrays of
no more than one batch are held at a time.

A result that does not fit the track table, as a fault of a backend or its service
could give, is an error of its variant and is never cached: a cached result is used
by every later run. A cached one that does not fit is asked for again.

The cache is one file under ``runtime.cache_dir`` that all runs share, so a resume
or a later run asks the backend only for what no run has received. The stage writes
what it used and counted to ``m2_backend.json``, from which the manifest's
``backend`` block is made, also by a run that skips the finished stage.
"""

import dataclasses
import json
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Any, Literal, NamedTuple

import numpy as np
import polars as pl
from numpy.typing import NDArray

from epispectra.bundle.manifest import identity_files
from epispectra.bundle.reader import Bundle
from epispectra.config import Config, config_hash
from epispectra.m2.atlas import AtlasBackend
from epispectra.m2.backend import BackendAuthError, SequenceBackend, TrackTable, VariantScores
from epispectra.m2.cache import LookupCache
from epispectra.m2.live import LiveBackend, LiveFill
from epispectra.m2.transform import AgTransform, load_ag_transform
from epispectra.pipeline import RunContext, UsageError
from epispectra.provenance import (
    API_KEY_ENV,
    StageRecord,
    make_stage_record,
    sha256_file,
    shown_path,
)
from epispectra.schemas import M1_VARIANTS, M2_TRACKS, M2_VARIANT

STAGE = "m2_lookup"
# ``prior`` for ``ag_source``, ``sequence`` for the backend.
SECTIONS = ("prior", "sequence")
VARIANT_OUTPUT = "m2_variant.parquet"
TRACKS_OUTPUT = "m2_tracks.parquet"
BACKEND_OUTPUT = "m2_backend.json"
CACHE_FILE = "lookups.sqlite"  # in ``runtime.cache_dir``
# Context tracks are not stored if the table could grow beyond this: a stored row
# takes about 170 bytes of memory at the peak, and a run must stay within 24 GB.
MAX_TRACK_ROWS = 50_000_000
_ROWS_BESIDE_CONTEXT = 50  # rows a variant can have from the other rules, generously

_BATCH = 500  # variants per cache read and per backend request
_TOP = 20
# TF-binding tracks of every biosample are stored from this absolute quantile.
STRONG_STORE_QUANTILE = 0.99

# The rules that store a track, in the order in which ``selected_by`` names them.
_RULES = ("context", "tf_strong", "top20", "top_output")
_CONTEXT, _TF_STRONG, _TOP20, _TOP_OUTPUT = (1 << bit for bit in range(len(_RULES)))
_SELECTED_BY = tuple(
    ",".join(rule for bit, rule in enumerate(_RULES) if mask >> bit & 1)
    for mask in range(1 << len(_RULES))
)

_TRACK_SCHEMA: dict[str, type[pl.DataType]] = {
    **dict.fromkeys(M2_TRACKS, pl.String),
    "raw_score": pl.Float32,
    "quantile_score": pl.Float32,
    "in_context": pl.Boolean,
    "scorer": pl.String,
    "target": pl.String,
}
_VARIANT_SCHEMA: dict[str, type[pl.DataType]] = {
    **dict.fromkeys(M2_VARIANT, pl.String),
    "avi": pl.Float64,
    "ag_impact": pl.Float64,
    "backend_missing": pl.Boolean,
    "status": pl.String,
    "n_tracks_stored": pl.UInt32,
}

_Floats = NDArray[np.float32]
# The stage stops when more than this share of the lookups fails, and warns when more than
# this share is found without the score that is needed.
MAX_FAIL_FRAC = 0.05
_Status = Literal["ok", "not_in_backend", "error"]


class LookupFailed(RuntimeError):  # noqa: N818 - the name other tasks import
    """Too many candidates could not be looked up."""


@dataclass(frozen=True)
class LookupResult:
    """What ``run_lookup`` found.

    ``variant`` has one row per variant, in the order of its first candidate: the
    ``M2_VARIANT`` columns, then ``status`` ("ok", "not_in_backend" or "error") and
    ``n_tracks_stored``. ``tracks`` has the ``M2_TRACKS`` columns, then ``scorer``
    and ``target``.
    """

    variant: pl.DataFrame
    tracks: pl.DataFrame
    stats: dict[
        str, int
    ]  # candidates, cache_hits, lookups, not_in_backend, live_filled, failed, no_score


class LookupProgress(NamedTuple):
    """How far the lookups are after a batch of the backend."""

    done: int  # variants with a result, from the cache or the backend
    candidates: int
    failed: int
    not_in_backend: int


class _Selection(NamedTuple):
    """The stored tracks of one variant."""

    tracks: NDArray[np.int32]  # rows of ``_Layout.frame``
    raw: _Floats
    quantile: _Floats
    rules: NDArray[np.uint8]  # bits of ``_RULES``


_NOTHING = _Selection(
    np.zeros(0, np.int32),
    np.zeros(0, np.float32),
    np.zeros(0, np.float32),
    np.zeros(0, np.uint8),
)


class _Layout:
    """The tracks of a backend in the order of (scorer, track_index), and their groups."""

    def __init__(
        self,
        tt: TrackTable,
        in_context: NDArray[np.bool_],
        strong: float,
        store_context: bool,
    ) -> None:
        if in_context.shape != (tt.frame.height,) or in_context.dtype != np.bool_:
            raise ValueError(
                f"in_context has shape {in_context.shape} and type {in_context.dtype}, "
                f"not one boolean for each of the {tt.frame.height} tracks"
            )
        numbered = tt.frame.with_row_index("_row").sort("scorer", "track_index")
        self.frame = numbered.drop("_row")
        self.in_context = in_context[numbered["_row"].to_numpy()]
        self.context = self.in_context if store_context else np.zeros_like(self.in_context)
        # In float32, so that a quantile of exactly ``strong`` counts.
        self.strong = np.float32(strong)
        output_type = self.frame["output_type"].to_numpy()
        self.tf_binding = output_type == "tf_binding"
        self.outputs = [np.flatnonzero(output_type == name) for name in np.unique(output_type)]
        # Scorer -> its place in this order and the places of those tracks in its block.
        self.scorers: dict[str, tuple[slice, NDArray[np.int64]]] = {}
        start = 0
        for (scorer,), part in self.frame.group_by("scorer", maintain_order=True):
            index = part["track_index"].to_numpy().astype(np.int64)
            self.scorers[str(scorer)] = (slice(start, start + part.height), index)
            start += part.height

    def misfit(self, scores: VariantScores) -> tuple[str, str] | None:
        """Why an ``ok`` result does not fit the tracks, by scorer and in words; None if it does.

        It fits with one block for each scorer, holding one value per track.
        """
        seen: set[str] = set()
        for block in scores.blocks:
            name = block.scorer
            if name not in self.scorers:
                return name, f"a block for scorer {name!r}, which the track table does not have"
            if name in seen:
                return name, f"two blocks for scorer {name!r}"
            seen.add(name)
            index = self.scorers[name][1]
            for values in (block.raw, block.quantile):
                if values is not None and values.shape != index.shape:
                    return name, f"scorer {name!r} has {values.size} values for {index.size} tracks"
        for name in self.scorers:
            if name not in seen:
                return name, f"no block for scorer {name!r}"
        return None

    def arrays(self, scores: VariantScores) -> tuple[_Floats, _Floats]:
        """The raw and quantile scores of all tracks, NaN where there is none."""
        raw = np.full(self.frame.height, np.nan, dtype=np.float32)
        quantile = raw.copy()
        for block in scores.blocks:
            if block.scorer not in self.scorers:
                raise ValueError(f"the track table has no scorer {block.scorer!r}")
            place, index = self.scorers[block.scorer]
            if block.raw.shape != index.shape:
                raise ValueError(
                    f"{scores.variant_id}: scorer {block.scorer!r} has {block.raw.size} "
                    f"scores for {index.size} tracks"
                )
            raw[place] = block.raw[index]
            if block.quantile is not None:
                quantile[place] = block.quantile[index]
        return raw, quantile

    def select(self, raw: _Floats, quantile: _Floats) -> _Selection:
        """The tracks that some rule stores. A missing quantile ranks nowhere."""
        size = np.abs(quantile)
        size[np.isnan(size)] = -1.0
        rules = np.zeros(size.size, dtype=np.uint8)
        rules[self.context] |= _CONTEXT
        rules[self.tf_binding & (size >= self.strong)] |= _TF_STRONG
        # Every track that reaches the 20th largest value, of which the first 20 stay.
        bound = np.partition(size, -_TOP)[-_TOP] if size.size > _TOP else -1.0
        high = np.flatnonzero((size >= bound) & (size >= 0.0))
        rules[high[np.argsort(-size[high], kind="stable")[:_TOP]]] |= _TOP20
        for rows in self.outputs:
            best = rows[np.argmax(size[rows])]
            if size[best] >= 0.0:
                rules[best] |= _TOP_OUTPUT
        chosen = np.flatnonzero(rules).astype(np.int32)
        return _Selection(chosen, raw[chosen], quantile[chosen], rules[chosen])

    def table(self, selections: Sequence[_Selection]) -> pl.DataFrame:
        """The rows of ``selections``, one after the other, without ``variant_id``."""
        parts = [_NOTHING, *selections]
        tracks = np.concatenate([part.tracks for part in parts])
        raw = np.concatenate([part.raw for part in parts])
        quantile = np.concatenate([part.quantile for part in parts])
        rules = np.concatenate([part.rules for part in parts])

        def of_track(name: str) -> pl.Series:
            return self.frame[name].gather(tracks)

        return pl.DataFrame(
            [
                of_track("output_type"),
                of_track("track_id"),
                of_track("biosample"),
                of_track("assay"),
                pl.Series("raw_score", raw).fill_nan(None),
                pl.Series("quantile_score", quantile).fill_nan(None),
                pl.Series("in_context", self.in_context[tracks], dtype=pl.Boolean),
                pl.Series("selected_by", _SELECTED_BY, dtype=pl.String).gather(rules),
                of_track("scorer"),
                of_track("target"),
            ]
        ).cast({name: dtype for name, dtype in _TRACK_SCHEMA.items() if name != "variant_id"})


def track_in_context(tt: TrackTable, bundle: Bundle, groups: Sequence[str]) -> NDArray[np.bool_]:
    """For each row of ``tt.frame``, whether its biosample belongs to one of ``groups``.

    A track belongs when its ontology term is that of a biosample of a group; with
    the group "all" every track does. Raises ``BundleError`` for an unknown group.
    """
    names = bundle.resolve_groups(groups)
    if "all" in names:
        return np.ones(tt.frame.height, dtype=np.bool_)
    terms = bundle.biosamples().filter(pl.col("group").is_in(names))["ontology_id"].drop_nulls()
    return tt.frame["ontology_curie"].is_in(terms.unique().implode()).fill_null(False).to_numpy()


def select_tracks(
    vs: VariantScores,
    tt: TrackTable,
    in_context: NDArray[np.bool_],
    strong: float = STRONG_STORE_QUANTILE,
    *,
    store_context: bool = True,
) -> pl.DataFrame:
    """The tracks of one variant that are stored, each in one row.

    ``selected_by`` names every rule that stores the track: ``context`` (all tracks
    in ``in_context``, unless ``store_context`` is false), ``tf_strong`` (every
    ``tf_binding`` track with an absolute quantile of at least ``strong``), ``top20``
    (the 20 largest absolute quantiles) and ``top_output`` (the largest of each
    output type). Of equal quantiles the first by (scorer, track_index) wins. The
    columns are ``M2_TRACKS`` without ``variant_id``, then ``scorer`` and ``target``.
    A variant that is not ``ok`` has no rows.
    """
    layout = _Layout(tt, in_context, strong, store_context)
    if vs.status != "ok":
        return layout.table([])
    return layout.table([layout.select(*layout.arrays(vs))])


_QUANTILE_SLACK = 1e-6  # more than float32 rounding of a value at 0 or 1


def _could_be_quantile(score: float) -> bool:
    """Whether a raw AVI score can be read as a quantile; a missing one can."""
    return bool(np.isnan(score)) or -_QUANTILE_SLACK <= score <= 1.0 + _QUANTILE_SLACK


class _Collected:
    """What is kept of each variant, by its position among the variants."""

    def __init__(
        self, count: int, backend: SequenceBackend, layout: _Layout, transform: AgTransform
    ) -> None:
        self.layout = layout
        self.source = transform.source
        self.scale = transform.input_scale
        self.status: list[_Status] = ["error"] * count
        self.score = np.full(count, np.nan)  # the raw score of ag_impact
        self.backend = [backend.name] * count
        self.model_version = [backend.model_version] * count
        self.selections = [_NOTHING] * count

    def take(self, position: int, scores: VariantScores) -> None:
        """Reduce a result that is not an error to what is stored of it."""
        self.status[position] = scores.status
        if scores.status != "ok":
            return
        raw, quantile = self.layout.arrays(scores)
        self.selections[position] = self.layout.select(raw, quantile)
        if self.source == "avi":
            score = np.nan if scores.avi is None else scores.avi
            if self.scale == "quantile" and not _could_be_quantile(score):
                raise ValueError(
                    f'ag_transform.json states input_scale "quantile", but the AVI score of '
                    f"{scores.variant_id} is {score:g}, which is not between 0 and 1. If the "
                    'AVI score is a Phred score, set input_scale to "phred" in ag_transform.json '
                    "of the bundle; what was received is in the cache and is not asked for again"
                )
        else:
            inside = np.abs(quantile[self.layout.in_context])
            inside = inside[~np.isnan(inside)]
            score = inside.max() if inside.size else np.nan
        self.score[position] = score

    def progress(self, failed: int) -> LookupProgress:
        absent = self.status.count("not_in_backend")
        return LookupProgress(self.status.count("ok") + absent, len(self.status), failed, absent)


class _Misfits:
    """Finds the results that do not fit the track table, and says so once for each kind."""

    def __init__(self, layout: _Layout, tell: Callable[[str], None] | None) -> None:
        self.layout = layout
        self.tell = tell
        self.told: set[tuple[str, str]] = set()

    def from_cache(self, scores: VariantScores) -> bool:
        return self._found(
            scores,
            "an entry of the cache",
            "the variant is asked for again",
        )

    def from_backend(self, backend: str, scores: VariantScores) -> bool:
        return self._found(
            scores,
            f"a result of backend {backend!r}",
            "it counts as a failed lookup and is not cached",
        )

    def _found(self, scores: VariantScores, what: str, then: str) -> bool:
        if scores.status != "ok":
            return False
        problem = self.layout.misfit(scores)
        if problem is None:
            return False
        scorer, words = problem
        if self.tell is not None and (what, scorer) not in self.told:
            self.told.add((what, scorer))
            self.tell(f"{what} does not fit the track table ({words}): {then}")
        return True


def _ask(
    backend: SequenceBackend,
    variant_ids: Sequence[str],
    handle: Callable[[VariantScores], None],
    unfit: Callable[[VariantScores], bool],
    retries: int,
    backoff: Callable[[int], float],
    sleep: Callable[[float], None],
    spare: float,
) -> list[str]:
    """Ask for a batch, then again for its errors, and return those that stay errors.

    A result is an error if its status says so or if it is ``unfit``. ``handle`` is
    given each other result as it arrives. In the last
    round the batch is given up as soon as more than ``spare`` variants have failed.
    """
    pending = list(variant_ids)
    for attempt in range(retries + 1):
        if attempt:
            sleep(backoff(attempt - 1))
        waiting = set(pending)
        errors: set[str] = set()
        for scores in backend.score_variants(pending):
            if scores.variant_id not in waiting:
                raise RuntimeError(f"backend {backend.name!r} gave a result that was not asked for")
            waiting.remove(scores.variant_id)
            if scores.status != "error" and not unfit(scores):
                handle(scores)
                continue
            errors.add(scores.variant_id)
            if attempt == retries and len(errors) > spare:
                return [v for v in pending if v in errors]
        if waiting:
            raise RuntimeError(f"backend {backend.name!r} gave no result for {len(waiting)}")
        pending = [v for v in pending if v in errors]
        if not pending:
            break
    return pending


def run_lookup(
    candidates: pl.DataFrame,
    backend: SequenceBackend,
    cache: LookupCache,
    transform: AgTransform,
    in_context: NDArray[np.bool_],
    live_fill: SequenceBackend | None = None,
    live_fill_max: int = 500,
    retries: int = 5,
    backoff: Callable[[int], float] = lambda k: min(60.0, 2.0**k),
    sleep: Callable[[float], None] = time.sleep,
    max_fail_frac: float = MAX_FAIL_FRAC,
    *,
    store_context: bool = True,
    on_batch: Callable[[LookupProgress], None] | None = None,
    on_misfit: Callable[[str], None] | None = None,
) -> LookupResult:
    """Score the variants of ``candidates`` and keep what later stages read.

    What ``cache`` has is read from it; the rest is asked of ``backend`` and stored
    as it arrives. An error is asked again ``retries`` times, after ``backoff(k)``
    seconds before retry ``k``. Variants that the backend does not have are not
    failures: ``live_fill`` is asked for up to ``live_fill_max`` of them, those with
    the largest ``alpha_pass1`` first. Its results are not cached.

    ``on_batch`` is called after each batch that went to ``backend``, also after the
    one that ends in ``LookupFailed``; not for what is read from the cache, nor for
    the batches of ``live_fill``.

    A result of a backend that does not fit its track table is an error of that
    variant: it is not cached. A cached result that does not fit is asked for again.
    ``on_misfit`` is told of it in a sentence, once for each scorer and source.

    ``cache`` must be that of ``backend``. The caller closes it, also when this
    raises, or the results that are not yet written are lost.

    Raises ``ValueError`` before any lookup if the backends do not fit the
    arguments, and ``LookupFailed`` once more than ``max_fail_frac`` of the variants
    have failed. It also raises ``ValueError`` at the first AVI score that cannot be a
    quantile when the transform says that it is one; what was received by then,
    that result included, is in the cache.
    """
    if transform.source == "avi" and not backend.has_avi:
        raise ValueError(
            f"backend {backend.name!r} has no AVI score, which ag_impact takes from it: "
            "set prior.ag_source: context_max"
        )
    tracks = backend.track_table()
    if live_fill is not None and live_fill.track_table().hash() != tracks.hash():
        raise ValueError(
            f"the track table of backend {live_fill.name!r} differs from that of "
            f"{backend.name!r}, so it cannot fill in for it"
        )
    ids: list[str] = candidates["variant_id"].unique(maintain_order=True).to_list()
    position = {variant_id: i for i, variant_id in enumerate(ids)}
    layout = _Layout(tracks, in_context, STRONG_STORE_QUANTILE, store_context)
    kept = _Collected(len(ids), backend, layout, transform)
    misfits = _Misfits(layout, on_misfit)
    allowed = len(ids) * max_fail_frac
    failed: list[str] = []

    def ask(
        source: SequenceBackend, batch: list[str], handle: Callable[[VariantScores], None]
    ) -> None:
        spare = allowed - len(failed)
        unfit = partial(misfits.from_backend, source.name)
        failed.extend(_ask(source, batch, handle, unfit, retries, backoff, sleep, spare))
        if on_batch is not None and handle is from_backend:
            on_batch(kept.progress(len(failed)))
        if len(failed) > allowed:
            raise LookupFailed(
                f"{len(failed)} of {len(ids)} lookups failed after {retries} retries, more "
                f"than {max_fail_frac:.0%}; what was received is in the cache"
            )

    def from_backend(scores: VariantScores) -> None:
        cache.put(scores)
        kept.take(position[scores.variant_id], scores)

    live_filled = 0

    def from_live(scores: VariantScores) -> None:
        nonlocal live_filled
        assert live_fill is not None
        if scores.status != "ok":
            return
        at = position[scores.variant_id]
        kept.backend[at], kept.model_version[at] = live_fill.name, live_fill.model_version
        kept.take(at, scores)
        live_filled += 1

    missing: list[str] = []
    for start in range(0, len(ids), _BATCH):
        batch = ids[start : start + _BATCH]
        found = cache.get_many(batch)
        for variant_id in batch:
            if variant_id in found and not misfits.from_cache(found[variant_id]):
                kept.take(position[variant_id], found[variant_id])
            else:
                missing.append(variant_id)
        del found  # the score arrays of one batch at a time
    for start in range(0, len(missing), _BATCH):
        ask(backend, missing[start : start + _BATCH], from_backend)

    absent = [i for i, status in enumerate(kept.status) if status == "not_in_backend"]
    if live_fill is not None:
        alpha = dict(candidates.group_by("variant_id").agg(pl.col("alpha_pass1").max()).iter_rows())
        chosen = sorted((ids[i] for i in absent), key=lambda v: (-alpha[v], v))[:live_fill_max]
        for start in range(0, len(chosen), _BATCH):
            ask(live_fill, chosen[start : start + _BATCH], from_live)
    for variant_id in failed:
        # Also a variant that the backend lacks and the live backend failed on.
        kept.status[position[variant_id]] = "error"

    stats = {
        "candidates": len(ids),
        "cache_hits": len(ids) - len(missing),
        "lookups": len(missing),
        "not_in_backend": len(absent),
        "live_filled": live_filled,
        "failed": len(failed),
        # Found, but without the score that ``transform`` takes the impact from.
        "no_score": sum(
            status == "ok" and bool(np.isnan(score))
            for status, score in zip(kept.status, kept.score, strict=True)
        ),
    }
    return LookupResult(_variant_table(ids, kept, transform), _tracks_table(ids, kept), stats)


def _variant_table(ids: list[str], kept: _Collected, transform: AgTransform) -> pl.DataFrame:
    score = kept.score
    return pl.DataFrame(
        {
            "variant_id": ids,
            "avi": score,
            "ag_impact": transform.impact(score),
            "ag_source": [transform.source] * len(ids),
            "backend": kept.backend,
            "model_version": kept.model_version,
            "backend_missing": np.isnan(score),
            "status": kept.status,
            "n_tracks_stored": [part.tracks.size for part in kept.selections],
        },
        schema=_VARIANT_SCHEMA,
    ).with_columns(pl.col("avi", "ag_impact").fill_nan(None))


def _tracks_table(ids: list[str], kept: _Collected) -> pl.DataFrame:
    """The stored tracks of all variants, in the order of ``ids``.

    The text columns are gathered from the track table and the IDs, so that equal
    texts share their bytes.
    """
    counts = [part.tracks.size for part in kept.selections]
    variant = np.repeat(np.arange(len(ids), dtype=np.uint32), counts)
    return kept.layout.table(kept.selections).select(
        pl.Series("variant_id", ids, dtype=pl.String).gather(variant), pl.all()
    )


def make_backend(cfg: Config) -> SequenceBackend | None:
    """The backend of ``sequence.backend``; None for "none". Nothing is sent to a service.

    Raises ``UsageError`` if the backend cannot be had: this version has no adapter
    for it, or the API key is not set. The pipeline calls this before any stage,
    unless the run that it resumes has finished the lookups, and the stage calls it.
    """
    if cfg.sequence.backend == "none":
        return None
    if cfg.sequence.backend == "atlas":
        try:
            return AtlasBackend.from_env(max_workers=cfg.sequence.max_workers)
        except (BackendAuthError, ValueError) as error:  # no key, or max_workers below 1
            raise UsageError(f'sequence.backend "atlas": {error}') from None
    if cfg.sequence.backend == "live":
        try:
            return LiveBackend.from_env(max_workers=cfg.sequence.max_workers)
        except (BackendAuthError, ValueError) as error:  # no key, or max_workers below 1
            raise UsageError(f'sequence.backend "live": {error}') from None
    raise UsageError(
        f'sequence.backend "{cfg.sequence.backend}" is not available in this version: '
        'set sequence.backend to "none", or use a dry run'
    )


def make_live(cfg: Config) -> LiveBackend | None:
    """The live backend, for live fill and the tier 2 analysis; None without an API key.

    Nothing is sent to a service: the client is made at the first request.
    """
    try:
        return LiveBackend.from_env(max_workers=cfg.sequence.max_workers)
    except BackendAuthError:
        return None


def inputs(ctx: RunContext) -> dict[str, Path]:
    """The files that the stage reads; without a backend the candidates only."""
    files = {"m1_variants": ctx.path("m1_variants.parquet")}
    if ctx.cfg.sequence.backend != "none":
        files["m3_groups"] = ctx.path("m3_groups.json")
        files |= identity_files(ctx.cfg.reference.bundle)
    return files


def run(ctx: RunContext) -> StageRecord:
    """Write the three ``m2_lookup`` files and return the record, which the caller writes.

    Nothing is written if the lookups end early, by ``LookupFailed``, a refused key or
    an interrupt; what was received by then is in the cache.
    """
    started = datetime.now(UTC)
    input_hashes = {name: sha256_file(path) for name, path in inputs(ctx).items()}
    candidates = ctx.read("m1_variants.parquet", M1_VARIANTS).filter("is_candidate")
    backend = make_backend(ctx.cfg)
    if backend is None:
        result, block = _without_backend(candidates, ctx.cfg.prior.ag_source)
        warnings: list[str] = []
    elif candidates.is_empty():
        # Nothing to look up: the backend is not asked, not even for its tracks.
        result, block = _without_backend(candidates, ctx.cfg.prior.ag_source)
        block["name"] = backend.name
        warnings = []
    else:
        result, block, warnings = _look_up(ctx, backend, candidates)
    ctx.write(VARIANT_OUTPUT, result.variant, M2_VARIANT)
    ctx.write(TRACKS_OUTPUT, result.tracks, M2_TRACKS)
    ctx.write_json(BACKEND_OUTPUT, block | {"stats": result.stats})
    counts = dict(result.stats)
    if block["context_tracks_stored"] is not None:
        counts["context_tracks_stored"] = int(block["context_tracks_stored"])
    return make_stage_record(
        STAGE,
        ctx.run_dir,
        input_hashes=input_hashes,
        config_hash=config_hash(ctx.cfg, SECTIONS),
        outputs=[VARIANT_OUTPUT, TRACKS_OUTPUT, BACKEND_OUTPUT],
        rows={VARIANT_OUTPUT: result.variant.height, TRACKS_OUTPUT: result.tracks.height},
        warnings=warnings,
        started=started,
        counts=counts,
    )


def manifest_block(run_dir: Path, cfg: Config) -> dict[str, Any]:
    """The manifest's ``backend`` entry, from what the stage left in ``run_dir``.

    A run without a finished lookup stage has made no lookups, unless the stage
    failed: how many it made is then not recorded, and the counts are null.
    """
    block: dict[str, Any] = {"name": cfg.sequence.backend, "lookups": 0}
    try:
        record = json.loads((run_dir / "stages" / f"{STAGE}.json").read_text(encoding="utf-8"))
        if record["status"] != "ok":
            if cfg.sequence.backend != "none":
                block |= {"lookups": None, "cache_hits": None, "failures": None}
            return block
        stored = json.loads((run_dir / BACKEND_OUTPUT).read_text(encoding="utf-8"))
        stats = stored["stats"]
        return stored | {"cache_hits": stats["cache_hits"], "failures": stats["failed"]}
    except (OSError, ValueError, KeyError):  # no record: the stage has not run
        return block


def _without_backend(
    candidates: pl.DataFrame, ag_source: str
) -> tuple[LookupResult, dict[str, Any]]:
    """The tables of a run with no backend: every candidate is ``backend_missing``."""
    ids = candidates["variant_id"].unique(maintain_order=True)
    variant = pl.DataFrame(
        {
            "variant_id": ids,
            "ag_source": [ag_source] * ids.len(),
            "backend": ["none"] * ids.len(),
            "backend_missing": [True] * ids.len(),
            "n_tracks_stored": [0] * ids.len(),
        }
    )
    variant = variant.select(
        pl.col(name).cast(dtype) if name in variant.columns else pl.lit(None, dtype).alias(name)
        for name, dtype in _VARIANT_SCHEMA.items()
    )
    stats = dict.fromkeys(
        (
            "candidates",
            "cache_hits",
            "lookups",
            "not_in_backend",
            "live_filled",
            "failed",
            "no_score",
        ),
        0,
    ) | {"candidates": ids.len()}
    block: dict[str, Any] = {
        "name": "none",
        "model_version": None,
        "scorer_hash": None,
        "lookups": 0,
        "ag_source": ag_source,
        "transform_version": None,
        "context_tracks_stored": None,
        "context_tracks_omitted": None,
    }
    return LookupResult(variant, pl.DataFrame(schema=_TRACK_SCHEMA), stats), block


def run_transform(
    frozen: AgTransform, source: Literal["avi", "context_max"], variants: int
) -> AgTransform:
    """The bundle's transform for the raw score that the config names.

    ``context_max`` is a quantile of tracks, whatever scale the bundle states for the
    AVI score. A transform made for ``context_max`` states no scale for an AVI score,
    so that pair is a ``ValueError`` when there are ``variants`` to score.
    """
    if source == "avi" and frozen.source == "context_max" and variants:
        raise ValueError(
            'prior.ag_source "avi": the transform of the bundle (ag_transform.json) was made '
            "for context_max and states no scale for an AVI score. Set prior.ag_source: "
            "context_max."
        )
    scale = "quantile" if source == "context_max" else frozen.input_scale
    return dataclasses.replace(frozen, source=source, input_scale=scale)


def _why_no_context_tracks(
    groups: Sequence[str], variants: int, in_context: int
) -> tuple[str, str] | None:
    """Why the context tracks are not stored, as a code and in words; None if they are."""
    if "all" in groups:
        return "groups_all", 'with the group "all" every track is in context'
    rows = variants * (in_context + _ROWS_BESIDE_CONTEXT)
    if rows > MAX_TRACK_ROWS:
        return "track_rows_limit", (
            f"{variants} candidates with {in_context} tracks in context could give {rows} "
            f"rows, more than {MAX_TRACK_ROWS}"
        )
    return None


def _look_up(
    ctx: RunContext, backend: SequenceBackend, candidates: pl.DataFrame
) -> tuple[LookupResult, dict[str, Any], list[str]]:
    """Look the candidates up through the cache; also the manifest entry and warnings."""
    cfg = ctx.cfg
    bundle = Bundle(cfg.reference.bundle)
    groups: list[str] = ctx.read_json("m3_groups.json")["groups"]
    frozen = load_ag_transform(bundle)
    variants = candidates["variant_id"].n_unique()
    transform = run_transform(frozen, cfg.prior.ag_source, variants)
    tracks = backend.track_table()
    in_context = track_in_context(tracks, bundle, groups)
    if transform.source == "context_max" and variants and not in_context.any():
        raise ValueError(
            f'prior.ag_source "context_max": backend "{backend.name}" has no track in the '
            f"groups {', '.join(groups)}, so no candidate would get a score. Set "
            'context.groups to other groups or to "all", or set sequence.backend to "none".'
        )
    omitted = _why_no_context_tracks(groups, variants, int(in_context.sum()))
    warnings: list[str] = []
    if omitted is not None:
        warnings.append(f"context tracks are not stored: {omitted[1]}")
        ctx.log.warning("%s: %s", STAGE, warnings[0])

    ctx.log.info("%s: %d candidates, backend %s", STAGE, variants, backend.name)
    path = cfg.runtime.cache_dir / CACHE_FILE
    cache = LookupCache(path, backend.name, backend.model_version, tracks.hash())
    live = (
        make_live(cfg) if cfg.sequence.backend == "atlas" and cfg.sequence.live_fill_max else None
    )
    fill = None if live is None else LiveFill(live, tracks, path)
    # The log gets shared with the run, and an absolute path can hold a name.
    ctx.log.info("%s: cache file %s", STAGE, shown_path(path, cfg.runtime.out_dir))

    def log_progress(at: LookupProgress) -> None:
        ctx.log.info(
            "%s: %d of %d candidates have a result, %d failed, %d not in backend",
            STAGE,
            *at,
        )

    try:
        result = run_lookup(
            candidates,
            backend,
            cache,
            transform,
            in_context,
            sleep=time.sleep,  # looked up now, not when run_lookup was defined
            live_fill=fill,
            live_fill_max=cfg.sequence.live_fill_max,
            store_context=omitted is None,
            on_batch=log_progress,
            on_misfit=partial(ctx.log.warning, "%s: %s", STAGE),
        )
    finally:
        cache.close()
        if fill is not None:
            fill.close()
    ctx.log.info("%s: %s", STAGE, ", ".join(f"{k} {v}" for k, v in result.stats.items()))
    warnings += _live_fill_warnings(cfg, ctx.log.warning, live, fill, result.stats)
    without, asked = result.stats["no_score"], result.stats["candidates"]
    if without > asked * MAX_FAIL_FRAC:
        warnings.append(
            f"{without} of {asked} candidates were found without the score that "
            f'prior.ag_source "{transform.source}" takes the impact from: they count as missing'
        )
        ctx.log.warning("%s: %s", STAGE, warnings[-1])
    if result.stats["failed"]:
        warnings.append(
            f"{result.stats['failed']} of {result.stats['candidates']} lookups failed: these "
            "candidates are treated as having no score. To ask for them again, run the same "
            "config without --resume (--resume skips this finished stage); the new run takes "
            "the other results from the cache"
        )
        ctx.log.warning("%s: %s", STAGE, warnings[-1])
    block: dict[str, Any] = {
        "name": backend.name,
        "model_version": backend.model_version,
        "scorer_hash": tracks.hash(),
        "lookups": result.stats["lookups"],
        "ag_source": transform.source,
        "transform_version": transform.version,
        "context_tracks_stored": omitted is None,
        "context_tracks_omitted": None if omitted is None else omitted[0],
    }
    if fill is not None and fill.started:
        block["live_fill"] = {
            "name": fill.name,
            "model_version": fill.model_version if fill.problem is None else None,
            "requested": fill.requested,
            "from_cache": fill.cached,
        }
    return result, block, warnings


def _live_fill_warnings(
    cfg: Config,
    warn: Callable[..., None],
    live: LiveBackend | None,
    fill: LiveFill | None,
    stats: dict[str, int],
) -> list[str]:
    """What to tell about live fill: that it is off, or that it has no key to be on."""
    said: list[str] = []
    if fill is not None and fill.problem is not None:
        said.append(fill.problem)
    elif (
        live is None
        and stats["not_in_backend"]
        and cfg.sequence.backend == "atlas"
        and cfg.sequence.live_fill_max
    ):
        said.append(
            f"{stats['not_in_backend']} candidates are not in the backend and there is no "
            f"live fill for them: {API_KEY_ENV} is not set"
        )
    for text in said:
        warn("%s: %s", STAGE, text)
    return said
