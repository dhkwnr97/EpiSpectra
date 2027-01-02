"""The scores of the candidates: from the cache, else from a backend.

A backend gives every track of a variant, which is too much to keep for all of them.
Each result is put into the cache and reduced at once to the score behind
``ag_impact`` and to the tracks that later stages read, so that the score arrays of
no more than one batch are held at a time.
"""

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal, NamedTuple

import numpy as np
import polars as pl
from numpy.typing import NDArray

from epispectra.bundle.reader import Bundle
from epispectra.m2.backend import SequenceBackend, TrackTable, VariantScores
from epispectra.m2.cache import LookupCache
from epispectra.m2.transform import AgTransform
from epispectra.schemas import M2_TRACKS, M2_VARIANT

_BATCH = 500  # variants per cache read and per backend request
_TOP = 20
_STRONG = 0.99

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
    stats: dict[str, int]  # candidates, cache_hits, lookups, not_in_backend, live_filled, failed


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
    strong: float = _STRONG,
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


class _Collected:
    """What is kept of each variant, by its position among the variants."""

    def __init__(
        self, count: int, backend: SequenceBackend, layout: _Layout, transform: AgTransform
    ) -> None:
        self.layout = layout
        self.source = transform.source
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
        else:
            inside = np.abs(quantile[self.layout.in_context])
            inside = inside[~np.isnan(inside)]
            score = inside.max() if inside.size else np.nan
        self.score[position] = score


def _ask(
    backend: SequenceBackend,
    variant_ids: Sequence[str],
    handle: Callable[[VariantScores], None],
    retries: int,
    backoff: Callable[[int], float],
    sleep: Callable[[float], None],
    spare: float,
) -> list[str]:
    """Ask for a batch, then again for its errors, and return those that stay errors.

    ``handle`` is given each result that is not an error as it arrives. In the last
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
            if scores.status != "error":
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
    max_fail_frac: float = 0.05,
    *,
    store_context: bool = True,
) -> LookupResult:
    """Score the variants of ``candidates`` and keep what later stages read.

    What ``cache`` has is read from it; the rest is asked of ``backend`` and stored
    as it arrives. An error is asked again ``retries`` times, after ``backoff(k)``
    seconds before retry ``k``. Variants that the backend does not have are not
    failures: ``live_fill`` is asked for up to ``live_fill_max`` of them, those with
    the largest ``alpha_pass1`` first. Its results are not cached.

    ``cache`` must be that of ``backend``. The caller closes it, also when this
    raises, or the results that are not yet written are lost.

    Raises ``ValueError`` before any lookup if the backends do not fit the
    arguments, and ``LookupFailed`` once more than ``max_fail_frac`` of the variants
    have failed.
    """
    if transform.source == "avi" and not backend.has_avi:
        raise ValueError(
            f"backend {backend.name!r} has no AVI score, which ag_impact takes from it: "
            'use a transform with source "context_max"'
        )
    tracks = backend.track_table()
    if live_fill is not None and live_fill.track_table().hash() != tracks.hash():
        raise ValueError(
            f"the track table of backend {live_fill.name!r} differs from that of "
            f"{backend.name!r}, so it cannot fill in for it"
        )
    ids: list[str] = candidates["variant_id"].unique(maintain_order=True).to_list()
    position = {variant_id: i for i, variant_id in enumerate(ids)}
    layout = _Layout(tracks, in_context, _STRONG, store_context)
    kept = _Collected(len(ids), backend, layout, transform)
    allowed = len(ids) * max_fail_frac
    failed: list[str] = []

    def ask(
        source: SequenceBackend, batch: list[str], handle: Callable[[VariantScores], None]
    ) -> None:
        spare = allowed - len(failed)
        failed.extend(_ask(source, batch, handle, retries, backoff, sleep, spare))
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
            if variant_id in found:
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
