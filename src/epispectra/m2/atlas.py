"""The precomputed scores of the AlphaGenome Atlas, through the ``alphagenome`` client.

``alphagenome`` is imported inside functions: importing this module does not load it,
and a run without this backend never does.

The key is read from the environment when the client is made, at the first request,
and is not kept here. The client's ``create`` opens a connection, so building the
backend does not call it.

No text of the client's exceptions, which may quote the request, goes into a result
or into an exception: only the class of the error and a gRPC status code.
"""

import math
import os
import threading
import time
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from functools import cached_property
from typing import Any, Literal, NamedTuple, Protocol, cast

import numpy as np
import polars as pl
from numpy.typing import NDArray

from epispectra.m2.backend import (
    SCORER_OUTPUT_TYPE,
    BackendAuthError,
    ScorerBlock,
    SequenceBackend,
    TrackTable,
    VariantScores,
    reduce_rows,
)
from epispectra.provenance import API_KEY_ENV

# The name of the AVI score in the service's scorer list (probe of 2027-01-01).
AVI_SCORER = "AVI_SCORE"

# Part of ``model_version``, so that the cache holds values of one set of rules. Raise it
# whenever a rule that shapes the stored values changes: the reduction of rows, the
# masking of rows of the other strand, or what counts as an ok result.
RULE_VERSION = 1

# Requests submitted and not yet given out, per worker. Only these are lost at an
# interrupt, and one waiting for each running one keeps the workers busy.
AHEAD = 2

_TRACK_SCHEMA: dict[str, type[pl.DataType]] = {
    "scorer": pl.String,
    "track_index": pl.UInt32,
    "track_id": pl.String,
    "output_type": pl.String,
    "biosample": pl.String,
    "ontology_curie": pl.String,
    "assay": pl.String,
    "target": pl.String,
    "strand": pl.String,
}


class AtlasError(RuntimeError):
    """The Atlas service cannot be used; the message is this package's own."""


class _Client(Protocol):
    """What the adapter calls of an ``alphagenome.atlas.atlas.AtlasClient``."""

    def scorer_metadata(self) -> Mapping[str, Any]: ...

    def query_variant(
        self, variant: Any, *, requested_scorers: Sequence[str]
    ) -> Mapping[str, Any]: ...


class _DeferredClient:
    """The client of ``atlas.create``, made at the first request."""

    def __init__(self, env: str, timeout: float | None) -> None:
        self.env = env
        self.timeout = timeout
        self._made: _Client | None = None
        self._lock = threading.Lock()

    def _client(self) -> _Client:
        with self._lock:
            if self._made is None:
                key = read_key(self.env)
                failure = None
                try:
                    from alphagenome.atlas import atlas

                    self._made = cast(_Client, atlas.create(key, timeout=self.timeout))
                except Exception as error:
                    failure = describe_error(error)
                del key  # not for a traceback that shows local variables
                # Raised out here, so that the client's exception is not chained to it.
                if failure is not None:
                    raise AtlasError(f"cannot connect to the Atlas service ({failure})")
            assert self._made is not None
            return self._made

    def scorer_metadata(self) -> Mapping[str, Any]:
        return self._client().scorer_metadata()

    def query_variant(self, variant: Any, *, requested_scorers: Sequence[str]) -> Mapping[str, Any]:
        return self._client().query_variant(variant, requested_scorers=requested_scorers)


class Scorers(NamedTuple):
    """What is requested of the service, from its scorer metadata."""

    table: TrackTable
    sizes: dict[str, int]  # the number of tracks of each scorer of the table
    labels: dict[str, list[tuple[str, str]]]  # (name, strand) of its tracks, if known
    avi: str | None


class AtlasBackend:
    """A ``SequenceBackend`` over an ``AtlasClient``.

    One request per variant and ``max_workers`` of them at a time. The scorers asked
    for are those of the service that ``SCORER_OUTPUT_TYPE`` names, or ``scorers``,
    and ``avi_scorer``, whose one value is the ``avi`` of a result. With
    ``avi_scorer=None``, or when the service does not list it, ``has_avi`` is false.

    The Atlas holds every single-base substitution, so a refusal of one is an error
    of that variant, which is not cached and counts as a failure, and not
    ``not_in_backend``.

    The service states no version, so ``model_version`` is made from the track table
    and ``RULE_VERSION``: it changes with the tracks and with the rules of this module
    that shape the stored values, not with a change of the values behind them.
    """

    name = "atlas"
    # Both come from the metadata, which takes a request: see ``__getattr__``.
    model_version: str
    has_avi: bool

    def __init__(
        self,
        client: object,
        max_workers: int = 10,
        scorers: Sequence[str] | None = None,
        *,
        avi_scorer: str | None = AVI_SCORER,
    ) -> None:
        if max_workers < 1:
            raise ValueError(f"max_workers is {max_workers}; it has to be at least 1")
        self.client = cast(_Client, client)
        self.max_workers = max_workers
        self._wanted = None if scorers is None else tuple(scorers)
        self._avi_scorer = avi_scorer
        if avi_scorer is None:
            self.has_avi = False

    @classmethod
    def from_env(
        cls,
        max_workers: int = 10,
        timeout: float | None = 120.0,
        env: str = API_KEY_ENV,
        *,
        avi_scorer: str | None = AVI_SCORER,
    ) -> "AtlasBackend":
        """A backend with the key of ``env``; nothing is sent until it is used.

        ``timeout`` is how long the first request waits for the connection, in
        seconds; None waits for ever. Raises ``BackendAuthError`` without a key.
        """
        read_key(env)
        return cls(_DeferredClient(env, timeout), max_workers, avi_scorer=avi_scorer)

    def __getattr__(self, name: str) -> str | bool:
        """``model_version`` and ``has_avi``, set when they are first read.

        Not properties: ``SequenceBackend`` declares plain attributes.
        """
        if name == "model_version":
            tracks = self.track_table().hash()[:12]
            self.model_version = f"atlas-{tracks}-r{RULE_VERSION}"
            return self.model_version
        if name == "has_avi":
            self.has_avi = self._scorers.avi is not None
            return self.has_avi
        raise AttributeError(name)

    def track_table(self) -> TrackTable:
        return self._scorers.table

    @cached_property
    def _scorers(self) -> Scorers:
        metadata = self._metadata()
        if self._wanted is None:
            wanted = [name for name in SCORER_OUTPUT_TYPE if name in metadata]
        else:
            unknown = [name for name in self._wanted if name not in metadata]
            if unknown:
                raise ValueError(f"the service has no scorer {', '.join(unknown)}")
            wanted = list(self._wanted)
        rows: list[dict[str, object]] = []
        sizes: dict[str, int] = {}
        labels: dict[str, list[tuple[str, str]]] = {}
        for scorer in wanted:
            if scorer == self._avi_scorer:
                continue
            frame = metadata[scorer].track_metadata
            # A scorer without tracks has no value to give and is not asked for.
            if not len(frame):
                continue
            sizes[scorer] = len(frame)
            rows.extend(track_rows(scorer, frame))
            if "name" in frame.columns and "strand" in frame.columns:
                labels[scorer] = track_labels(frame)
        if not sizes:
            raise AtlasError(
                "the Atlas service has tracks for none of the scorers that are used: "
                f"{', '.join(wanted or SCORER_OUTPUT_TYPE)}"
            )
        table = TrackTable(pl.DataFrame(rows, schema=_TRACK_SCHEMA))
        avi = self._avi_scorer if self._avi_scorer in metadata else None
        return Scorers(table, sizes, labels, avi)

    def _metadata(self) -> Mapping[str, Any]:
        try:
            return self.client.scorer_metadata()
        except (BackendAuthError, AtlasError):  # ours already
            raise
        except Exception as error:
            kind, failure = classify_error(error), describe_error(error)
        what = f"the request for the scorer metadata of the Atlas service failed ({failure})"
        if kind == "auth":
            raise BackendAuthError(f"the Atlas service refused the credentials: {what}")
        raise AtlasError(f"{what}; a key that is not valid can be the cause")

    def score_variants(self, variant_ids: Sequence[str]) -> Iterator[VariantScores]:
        """One result for each ID, each as soon as it is there."""
        if not variant_ids:
            return
        scorers = self._scorers  # connects, before the threads start
        from alphagenome.data import genome

        requested = [*scorers.sizes, *([scorers.avi] if scorers.avi else [])]
        yield from run_bounded(
            variant_ids,
            lambda variant_id: self._score(variant_id, genome.Variant, requested, scorers),
            self.max_workers,
            "atlas",
        )

    def _score(
        self,
        variant_id: str,
        make_variant: Any,
        requested: Sequence[str],
        scorers: Scorers,
    ) -> VariantScores:
        """The result of one variant; only a refused key raises."""
        try:
            chrom, pos, ref, alt = parse_variant_id(variant_id)
            variant = make_variant(chrom, pos, ref, alt)
        except ValueError:
            return error_result(variant_id, "not a variant that the client accepts (ValueError)")
        try:
            response = self.client.query_variant(variant, requested_scorers=list(requested))
        except Exception as error:
            kind, failure = _kind_of_failure(error), describe_error(error)
        else:
            try:
                return result_from_response(variant_id, response, scorers)
            except ResponseError as error:
                return error_result(variant_id, str(error))
            except Exception as error:  # a response of another form than expected
                return error_result(
                    variant_id, f"the response cannot be read ({describe_error(error)})"
                )
        if kind == "auth":
            raise BackendAuthError(f"the Atlas service refused the credentials ({failure})")
        return _failure(variant_id, kind, failure, substitution=len(ref) == 1 and len(alt) == 1)


def run_bounded(
    variant_ids: Sequence[str],
    score_one: Callable[[str], VariantScores],
    max_workers: int,
    thread_prefix: str,
) -> Iterator[VariantScores]:
    """Run ``score_one`` on a thread pool and yield each result as soon as it is there.

    At most ``AHEAD * max_workers`` requests are submitted and not yet given out. A
    ``score_one`` that raises (a refused key) does so after the results that arrived
    with it have been given out; what has not started is then not sent.
    """
    waiting = iter(variant_ids)
    pool = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix=thread_prefix)
    pending: set[Future[VariantScores]] = set()
    try:
        while True:
            for variant_id in waiting:
                pending.add(pool.submit(score_one, variant_id))
                if len(pending) >= AHEAD * max_workers:
                    break
            if not pending:
                return
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            # The results first: a refused key must not drop one that arrived.
            for future in sorted(done, key=lambda f: f.exception() is not None):
                yield future.result()
    finally:
        # After an interrupt or a refused key, what has not started is not sent.
        pool.shutdown(wait=False, cancel_futures=True)


def parse_variant_id(variant_id: str) -> tuple[str, int, str, str]:
    """``chr:pos:ref:alt`` as its four parts; the position is 1-based."""
    parts = variant_id.split(":")
    if len(parts) == 4 and all(parts) and parts[1].isascii() and parts[1].isdigit():
        chrom, pos, ref, alt = parts
        if int(pos) >= 1:
            return chrom, int(pos), ref, alt
    raise ValueError(f"{variant_id!r} is not a variant ID of the form chr:pos:ref:alt")


def classify_error(exc: BaseException) -> Literal["not_in_backend", "error", "auth"]:
    """What an exception of the client says about a lookup.

    The client turns NOT_FOUND and INVALID_ARGUMENT into ``ValueError``, and
    UNAUTHENTICATED and PERMISSION_DENIED into ``PermissionError``.
    """
    if isinstance(exc, ValueError):
        return "not_in_backend"
    if isinstance(exc, PermissionError):
        return "auth"
    return "error"


def _kind_of_failure(error: BaseException) -> Literal["not_in_backend", "error", "auth"]:
    """``classify_error``, but a ``ValueError`` is absence only if the service said so.

    The client's own conversion of a response raises ``ValueError`` too. The client
    raises NOT_FOUND and INVALID_ARGUMENT from the gRPC error, so that is where to tell.
    """
    kind = classify_error(error)
    if kind == "not_in_backend" and status_name(error.__cause__) not in _ABSENT:
        return "error"
    return kind


def anndata_to_block(scorer: str, adata: object, n_tracks: int) -> ScorerBlock:
    """The scores of one scorer as one value per track, without any transform.

    ``.X`` is raw and ``.layers["quantiles"]``, if there, quantile. Several rows (one
    per gene or junction) are reduced with ``reduce_rows``; no row gives NaN.
    """
    data = cast(Any, adata)
    raw: NDArray[np.float32] = np.asarray(data.X, dtype=np.float32)
    quantile = None
    if "quantiles" in data.layers:
        quantile = np.asarray(data.layers["quantiles"], dtype=np.float32)
    if raw.ndim == 2 and raw.shape[0] == 0:
        raw = np.zeros((0, n_tracks), dtype=np.float32)
        quantile = None if quantile is None else raw
    if raw.ndim != 2 or raw.shape[1] != n_tracks:
        raise ValueError(f"scorer {scorer!r} gave shape {raw.shape} for {n_tracks} tracks")
    other = _other_strand(data, raw.shape)
    if other is not None:
        raw = np.where(other, np.float32(np.nan), raw)
        quantile = None if quantile is None else np.where(other, np.float32(np.nan), quantile)
    reduced, reduced_quantile = reduce_rows(raw, quantile)
    return ScorerBlock(scorer, reduced, reduced_quantile)


class Probe(NamedTuple):
    """How a few trial lookups went."""

    variants_per_second: float
    ok: int
    not_in_backend: int
    with_avi: int  # of ``ok``, those that carried the AVI score
    with_quantile: int  # of ``ok``, those with a quantile of some track


def probe_lookups(backend: SequenceBackend, variant_ids: Sequence[str]) -> Probe:
    """Time the lookup of ``variant_ids``; the metadata request is not timed.

    Raises ``AtlasError`` if a lookup fails or none finds its variant, since the
    time then says nothing about a run.
    """
    backend.track_table()
    started = time.perf_counter()
    results = list(backend.score_variants(variant_ids))
    seconds = max(time.perf_counter() - started, 1e-9)
    status = Counter(result.status for result in results)
    if status["error"]:
        first = next(result.error for result in results if result.status == "error")
        raise AtlasError(f"{status['error']} of {len(results)} lookups failed: {first}")
    if not status["ok"]:
        raise AtlasError(f"none of {len(results)} lookups found its variant")
    found = [result for result in results if result.status == "ok"]
    return Probe(
        len(results) / seconds,
        status["ok"],
        status["not_in_backend"],
        with_avi=sum(r.avi is not None and math.isfinite(r.avi) for r in found),
        with_quantile=sum(
            any(b.quantile is not None and np.isfinite(b.quantile).any() for b in r.blocks)
            for r in found
        ),
    )


def measure_throughput(backend: SequenceBackend, variant_ids: Sequence[str]) -> float:
    """Variants per second; see ``probe_lookups``."""
    return probe_lookups(backend, variant_ids).variants_per_second


def _failure(
    variant_id: str, kind: Literal["not_in_backend", "error"], failure: str, substitution: bool
) -> VariantScores:
    """The result of a lookup that the client ended with an exception."""
    if kind == "error":
        return error_result(variant_id, f"the Atlas request failed ({failure})")
    # INVALID_ARGUMENT looks like NOT_FOUND here, and a substitution is never absent:
    # taking a faulty request for absence would end a run as ok and keep "not in the
    # Atlas" in the cache for every later one.
    if substitution:
        return error_result(
            variant_id,
            f"the Atlas refused a single-base substitution, which it holds ({failure})",
        )
    return VariantScores(variant_id, "not_in_backend")


def _other_strand(data: Any, shape: tuple[int, ...]) -> NDArray[np.bool_] | None:
    """The cells of gene and track on opposite strands, as the client's ``tidy_anndata``
    drops them; None if the response holds no strand of the genes or of the tracks.

    A gene or track with strand ``.`` or none is never opposite to the other.
    """
    if "strand" not in data.obs.columns or "strand" not in data.var.columns:
        return None
    gene = np.asarray(data.obs["strand"], dtype=object)
    track = np.asarray(data.var["strand"], dtype=object)
    if gene.shape != (shape[0],) or track.shape != (shape[1],):
        return None
    gene_column, track_row = gene[:, None], track[None, :]
    return ((gene_column == "+") & (track_row == "-")) | ((gene_column == "-") & (track_row == "+"))


class ResponseError(ValueError):
    """A response that cannot be a result; the message is this package's own."""


def result_from_response(
    variant_id: str, response: Mapping[str, Any], scorers: Scorers
) -> VariantScores:
    """A response as a result: one block for each scorer, of NaN where it says nothing."""
    blocks: list[ScorerBlock] = []
    for scorer, size in scorers.sizes.items():
        data = response.get(scorer)
        if data is None:
            missing = np.full(size, np.nan, dtype=np.float32)
            blocks.append(ScorerBlock(scorer, missing, missing.copy()))
            continue
        block = anndata_to_block(scorer, data, size)
        check_track_order(scorer, data, scorers.labels.get(scorer))
        blocks.append(block)
    # A service that answers without scores, or with other scorers than asked for, must
    # not give a result that is cached as found.
    if not any(has_value(block) for block in blocks):
        raise ResponseError("the response holds no score of the requested scorers")
    return VariantScores(variant_id, "ok", tuple(blocks), avi=_avi(response, scorers.avi))


def check_track_order(scorer: str, data: Any, expected: list[tuple[str, str]] | None) -> None:
    """Raise ``ResponseError`` if the tracks of ``data`` are not those of the metadata.

    Values are stored by position, so another order would go unnoticed. Nothing is
    checked without expected labels or if the response has no name and strand.
    """
    if (
        expected
        and {"name", "strand"} <= set(data.var.columns)
        and track_labels(data.var) != expected
    ):
        raise ResponseError(
            f"the tracks of scorer {scorer!r} are not in the order of the scorer metadata"
        )


def has_value(block: ScorerBlock) -> bool:
    found = bool(np.isfinite(block.raw).any())
    return found or (block.quantile is not None and bool(np.isfinite(block.quantile).any()))


def _avi(response: Mapping[str, Any], scorer: str | None) -> float | None:
    """The raw score of the AVI scorer, which has one row and one track."""
    data = None if scorer is None else response.get(scorer)
    if data is None:
        return None
    values = np.asarray(data.X, dtype=np.float32).ravel()
    if values.size == 0:
        return None
    if values.size != 1:
        raise ValueError(f"scorer {scorer!r} gave {values.size} values, not one")
    value = float(values[0])
    return None if math.isnan(value) else value


def track_labels(frame: Any) -> list[tuple[str, str]]:
    return [
        (str(name), str(strand))
        for name, strand in zip(frame["name"], frame["strand"], strict=True)
    ]


def track_rows(scorer: str, frame: Any) -> Iterator[dict[str, object]]:
    """The track table rows of one scorer, in the order of its metadata."""
    import pandas

    def text(record: Mapping[str, Any], *names: str) -> str | None:
        for name in names:
            value = record.get(name)
            if value is not None and not pandas.isna(value) and str(value):
                return str(value)
        return None

    for index, record in enumerate(cast(list[dict[str, Any]], frame.to_dict("records"))):
        yield {
            "scorer": scorer,
            "track_index": index,
            "track_id": text(record, "name") or f"{scorer}:{index}",
            "output_type": SCORER_OUTPUT_TYPE.get(scorer, "other"),
            "biosample": text(record, "biosample_name", "gtex_tissue"),
            "ontology_curie": text(record, "ontology_curie"),
            "assay": text(record, "Assay title") or scorer,
            "target": text(record, "transcription_factor", "histone_mark"),
            "strand": text(record, "strand") or ".",
        }


def read_key(env: str) -> str:
    key = os.environ.get(env)
    if not key:
        raise BackendAuthError(f"the environment variable {env} is not set")
    return key


_ABSENT = ("NOT_FOUND", "INVALID_ARGUMENT")


def status_name(error: BaseException | None) -> str | None:
    """The name of the gRPC status code of ``error``, if it is a gRPC error."""
    code = getattr(error, "code", None)
    if error is None or not callable(code):
        return None
    name = getattr(code(), "name", None)
    return name if isinstance(name, str) else None


def describe_error(error: BaseException) -> str:
    """The class of an error and its gRPC status code, never its text.

    The client raises a converted error from the gRPC error, which has the code.
    """
    name = type(error).__name__
    for source in (error, error.__cause__):
        code = getattr(source, "code", None)
        if callable(code):
            status = getattr(code(), "name", None)
            if isinstance(status, str):
                return f"{name}, status {status}"
    return name


def error_result(variant_id: str, message: str) -> VariantScores:
    return VariantScores(variant_id, "error", error=message)
