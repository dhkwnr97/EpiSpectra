"""The AlphaGenome model itself, through the ``alphagenome`` v1 client.

This is the second ``SequenceBackend``, beside the Atlas. It scores a variant by a
request to the model, so it scores any variant, and it also offers what the Atlas
cannot: the mutagenesis of the bases around a variant (``ism``) and the prediction of
the reference sequence (``predict_reference``).

What the installed client (``alphagenome`` 2.1.0, ``models/v1``) does, and this module
follows:

* The scorers are the client's ``RECOMMENDED_VARIANT_SCORERS`` under the names of
  ``SCORER_OUTPUT_TYPE``, the scorers that the Atlas adapter uses. The client has no
  AVI scorer, so ``has_avi`` is false.
* ``DnaClient`` does not convert gRPC errors: a failed call raises ``grpc.RpcError``
  (after the client's own retry of RESOURCE_EXHAUSTED and UNAVAILABLE), or
  ``ValueError`` for a request that it rejects itself. ``classify_live_error`` reads the
  status code. A model scores any variant, so a refusal is an error of that variant and
  never ``not_in_backend``.
* ``create(timeout=...)`` is how long the connection is waited for; a request has no
  time-out of its own.
* A request takes an interval of one of four lengths. ``Interval.resize`` keeps it
  centred; near a chromosome end the interval runs past it and the service pads with N.

``alphagenome`` is imported inside functions: importing this module does not load it,
and a run without this backend never does. The key is read from the environment when the
client is made, at the first request, and is not kept here. No text of the client's
exceptions, which may quote the request, goes into a result or into an exception: only
the class of the error and a gRPC status code.
"""

import hashlib
import json
import logging
import threading
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any, Literal, Protocol, TypeVar, cast

import numpy as np
import polars as pl
from numpy.typing import NDArray

from epispectra.m2.atlas import (
    RULE_VERSION,
    ResponseError,
    Scorers,
    anndata_to_block,
    check_track_order,
    describe_error,
    error_result,
    parse_variant_id,
    read_key,
    result_from_response,
    run_bounded,
    status_name,
    track_labels,
    track_rows,
)
from epispectra.m2.backend import (
    SCORER_OUTPUT_TYPE,
    BackendAuthError,
    ScorerBlock,
    SequenceBackend,
    TrackTable,
    VariantScores,
)
from epispectra.m2.cache import LookupCache
from epispectra.provenance import API_KEY_ENV

log = logging.getLogger(__name__)

# Part of ``model_version``, for the rules of this module that shape the stored values: the
# interval, the scorers' settings, the unmerged strands. ``RULE_VERSION`` of the Atlas
# adapter, whose conversion of responses is used here, is the visible part of the version.
LIVE_RULE_VERSION = 1
GENERATION = "v1"
DEFAULT_MODEL = "default"  # what the client asks for when it names no model version
SEQUENCE_LENGTH = 2**20  # bp of the interval of a request; the longest one the client offers
SUPPORTED_LENGTHS = (2**14, 2**17, 2**19, 2**20)
_ACCESSIBILITY = ("DNASE", "ATAC")  # outputs of ``predict_reference``, in this order
_AUTH_CODES = ("UNAUTHENTICATED", "PERMISSION_DENIED")
_ISM_WORKERS = 3  # the client splits an ISM interval into chunks of 10 bp: 21 bp are 3 requests

_T = TypeVar("_T")


class LiveError(RuntimeError):
    """The live service cannot be used; the message is this package's own."""


@dataclass(frozen=True)
class RefPrediction:
    """The predicted accessibility of a reference interval.

    ``start`` and ``end`` are the 0-based, half-open interval that was asked for; near a
    chromosome start ``start`` is below 0 and the bins before position 0 are predictions
    for padding. ``resolution`` is bp per bin, as the client returned it; ``values`` has
    one row per bin and one column per row of ``tracks`` (``track_id``, ``assay``,
    ``ontology_curie``).
    """

    chrom: str
    start: int
    end: int
    resolution: int
    tracks: pl.DataFrame
    values: NDArray[np.float32]


class _Client(Protocol):
    """What the adapter calls of an ``alphagenome.models.v1.dna_client.DnaClient``."""

    def output_metadata(self) -> Any: ...

    def score_variant(
        self,
        interval: Any,
        variant: Any,
        variant_scorers: Sequence[Any] = (),
        *,
        merge_stranded_gene_tracks: bool = True,
    ) -> Sequence[Any]: ...

    def score_ism_variants(
        self,
        interval: Any,
        ism_interval: Any,
        variant_scorers: Sequence[Any] = (),
        *,
        progress_bar: bool = True,
        max_workers: int = 5,
        merge_stranded_gene_tracks: bool = True,
    ) -> Sequence[Sequence[Any]]: ...

    def predict_interval(
        self, interval: Any, *, requested_outputs: Sequence[Any], ontology_terms: Any
    ) -> Any: ...


class _DeferredClient:
    """The client of ``dna_client.create``, made at the first request."""

    def __init__(self, env: str, timeout: float | None, model: str) -> None:
        self.env = env
        self.timeout = timeout
        self.model = model
        self._made: _Client | None = None
        self._lock = threading.Lock()

    def _client(self) -> _Client:
        with self._lock:
            if self._made is None:
                key = read_key(self.env)
                failure = None
                try:
                    from alphagenome.models.v1 import dna_client

                    version = (
                        None
                        if self.model == DEFAULT_MODEL
                        else dna_client.ModelVersion[self.model.upper()]
                    )
                    self._made = cast(
                        _Client, dna_client.create(key, model_version=version, timeout=self.timeout)
                    )
                except Exception as error:
                    failure = describe_error(error)
                del key  # not for a traceback that shows local variables
                # Raised out here, so that the client's exception is not chained to it.
                if failure is not None:
                    raise LiveError(f"cannot connect to the AlphaGenome service ({failure})")
            assert self._made is not None
            return self._made

    def output_metadata(self) -> Any:
        return self._client().output_metadata()

    def score_variant(self, *args: Any, **kwargs: Any) -> Sequence[Any]:
        return self._client().score_variant(*args, **kwargs)

    def score_ism_variants(self, *args: Any, **kwargs: Any) -> Sequence[Sequence[Any]]:
        return self._client().score_ism_variants(*args, **kwargs)

    def predict_interval(self, *args: Any, **kwargs: Any) -> Any:
        return self._client().predict_interval(*args, **kwargs)


def classify_live_error(error: BaseException) -> Literal["auth", "error"]:
    """What an exception of the v1 client says about a request.

    The client raises ``grpc.RpcError`` with the status code of the call, or
    ``ValueError`` for a request that it rejects itself. Only a refusal of the
    credentials is special; a model scores any variant, so nothing is "not in the backend".
    """
    if isinstance(error, PermissionError):
        return "auth"
    codes = (status_name(error), status_name(error.__cause__))
    return "auth" if any(code in _AUTH_CODES for code in codes) else "error"


def _request(what: str, call: Callable[[], _T]) -> _T:
    """``call()``, with a failure as ``BackendAuthError`` or ``LiveError`` of this module's words."""
    try:
        return call()
    except (BackendAuthError, LiveError):  # ours already
        raise
    except Exception as error:
        kind, failure = classify_live_error(error), describe_error(error)
    # Raised out here, so that the client's exception is not chained to it.
    if kind == "auth":
        raise BackendAuthError(f"the AlphaGenome service refused the credentials ({failure})")
    raise LiveError(f"{what} failed ({failure})")


class LiveBackend:
    """A ``SequenceBackend`` over a v1 ``DnaClient``, with mutagenesis and reference prediction.

    One request per variant and ``max_workers`` of them at a time. The scorers are those of
    ``scorers`` (see the module text) that the service has tracks for; the track table is
    built from the client's ``output_metadata``, one request, at the first use.

    ``sequence_length`` is the length of the interval that a variant is scored in, and
    ``ism_length`` that of a mutagenesis; both are centred on the variant. ``model`` names
    the model version that the client was made for, as part of ``model_version``.

    The service states no version, so ``model_version`` is made from what is requested
    (generation, model, scorers and their settings, interval length), the tracks and the
    rules of the adapter: ``live-<hash of 12 hex digits>-r<RULE_VERSION>``. It does not
    change with a change of the model behind the service.
    """

    name = "live"
    has_avi = False  # the v1 client has no AVI scorer
    # It comes from the metadata, which takes a request: see ``__getattr__``.
    model_version: str

    def __init__(
        self,
        client: object,
        max_workers: int = 10,
        *,
        sequence_length: int = SEQUENCE_LENGTH,
        ism_length: int = SEQUENCE_LENGTH,
        model: str = DEFAULT_MODEL,
    ) -> None:
        if max_workers < 1:
            raise ValueError(f"max_workers is {max_workers}; it has to be at least 1")
        for length in (sequence_length, ism_length):
            if length not in SUPPORTED_LENGTHS:
                raise ValueError(f"an interval of {length} bp is not one of {SUPPORTED_LENGTHS}")
        self.client = cast(_Client, client)
        self.max_workers = max_workers
        self.sequence_length = sequence_length
        self.ism_length = ism_length
        self.model = model
        self.scorers = _recommended_scorers()

    @classmethod
    def from_env(
        cls,
        timeout: float | None = 300.0,
        env: str = API_KEY_ENV,
        *,
        max_workers: int = 10,
        model: str = DEFAULT_MODEL,
    ) -> "LiveBackend":
        """A backend with the key of ``env``; nothing is sent until it is used.

        ``timeout`` is how long the first request waits for the connection, in seconds; None
        waits for ever. ``model`` is ``"default"`` or the name of a ``ModelVersion``
        (``"fold_0"``). Raises ``BackendAuthError`` without a key.
        """
        read_key(env)
        if model != DEFAULT_MODEL:
            from alphagenome.models.v1 import dna_client

            if model.upper() not in dna_client.ModelVersion.__members__:
                raise ValueError(f"{model!r} is not a model version of the client")
        return cls(_DeferredClient(env, timeout, model), max_workers, model=model)

    def __getattr__(self, name: str) -> str:
        """``model_version``, set when it is first read. Not a property: see the protocol."""
        if name == "model_version":
            self.model_version = self._make_version()
            return self.model_version
        raise AttributeError(name)

    def _make_version(self) -> str:
        layout = self._layout
        payload = {
            "generation": GENERATION,
            "model": self.model,
            "rules": [RULE_VERSION, LIVE_RULE_VERSION],
            "interval": self.sequence_length,
            "merge_stranded_gene_tracks": False,
            "scorers": [[name, str(self.scorers[name])] for name in layout.sizes],
            "tracks": layout.table.hash(),
        }
        text = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]
        return f"live-{digest}-r{RULE_VERSION}"

    def track_table(self) -> TrackTable:
        return self._layout.table

    @cached_property
    def _layout(self) -> Scorers:
        metadata = _request("the request for the output metadata", self.client.output_metadata)
        rows: list[dict[str, object]] = []
        sizes: dict[str, int] = {}
        labels: dict[str, list[tuple[str, str]]] = {}
        for name, scorer in self.scorers.items():
            frame = metadata.get(scorer.requested_output)
            # A scorer without tracks has no value to give and is not asked for.
            if frame is None or not len(frame):
                continue
            sizes[name] = len(frame)
            rows.extend(track_rows(name, frame))
            if "name" in frame.columns and "strand" in frame.columns:
                labels[name] = track_labels(frame)
        if not sizes:
            raise LiveError(
                "the AlphaGenome service has tracks for none of the scorers that are used: "
                f"{', '.join(self.scorers)}"
            )
        schema: dict[str, type[pl.DataType]] = {
            **dict.fromkeys(
                ("scorer", "track_id", "output_type", "biosample", "ontology_curie", "assay"),
                pl.String,
            ),
            "target": pl.String,
            "strand": pl.String,
            "track_index": pl.UInt32,
        }
        return Scorers(TrackTable(pl.DataFrame(rows, schema=schema)), sizes, labels, None)

    # -- variant scores ---------------------------------------------------------------------

    def score_variants(self, variant_ids: Sequence[str]) -> Iterator[VariantScores]:
        """One result for each ID, each as soon as it is there."""
        if not variant_ids:
            return
        layout = self._layout  # connects, before the threads start
        from alphagenome.data import genome

        names = list(layout.sizes)
        scorers = [self.scorers[name] for name in names]
        yield from run_bounded(
            variant_ids,
            lambda variant_id: self._score(variant_id, genome, names, scorers, layout),
            self.max_workers,
            "live",
        )

    def _score(
        self, variant_id: str, genome: Any, names: list[str], scorers: list[Any], layout: Scorers
    ) -> VariantScores:
        """The result of one variant; only a refused key raises."""
        try:
            chrom, pos, ref, alt = parse_variant_id(variant_id)
            variant = genome.Variant(chrom, pos, ref, alt)
        except ValueError:
            return error_result(variant_id, "not a variant that the client accepts (ValueError)")
        interval = variant.reference_interval.resize(self.sequence_length)
        try:
            scores = self.client.score_variant(
                interval, variant, scorers, merge_stranded_gene_tracks=False
            )
        except Exception as error:
            kind, failure = classify_live_error(error), describe_error(error)
        else:
            if len(scores) != len(names):
                return error_result(
                    variant_id, f"the response has {len(scores)} scores for {len(names)} scorers"
                )
            try:
                return result_from_response(
                    variant_id, dict(zip(names, scores, strict=True)), layout
                )
            except ResponseError as error:
                return error_result(variant_id, str(error))
            except Exception as error:  # a response of another form than expected
                return error_result(
                    variant_id, f"the response cannot be read ({describe_error(error)})"
                )
        if kind == "auth":
            raise BackendAuthError(f"the AlphaGenome service refused the credentials ({failure})")
        return error_result(variant_id, f"the AlphaGenome request failed ({failure})")

    # -- in silico mutagenesis --------------------------------------------------------------

    def ism(
        self, variant_id: str, scorer: str, track_index: int, flank: int = 10
    ) -> NDArray[np.float32]:
        """The raw scores of every substitution within ``flank`` bp of the variant's position.

        The shape is ``(2 * flank + 1, 4)``, with the columns A, C, G and T, the rows
        running from ``pos - flank`` to ``pos + flank`` (``pos`` of the ID, also for an
        indel). The reference base of a position has 0; a substitution that the response
        lacks, and a score that is missing, are NaN. Several rows of the scorer (one per
        gene or junction) are reduced as for a variant.

        Raises ``ValueError`` for a request that cannot be made (the scorer or track is not
        in the track table, or the window reaches before the chromosome start),
        ``BackendAuthError`` for a refused key and ``LiveError`` for any other failure.
        """
        chrom, pos, _, _ = parse_variant_id(variant_id)
        layout = self._layout
        if scorer not in layout.sizes:
            raise ValueError(f"the live backend has no scorer {scorer!r}")
        size = layout.sizes[scorer]
        if not 0 <= track_index < size:
            raise ValueError(f"scorer {scorer!r} has {size} tracks, not a track {track_index}")
        if flank < 0:
            raise ValueError(f"flank is {flank}; it cannot be negative")
        start = pos - 1 - flank
        if start < 0:
            raise ValueError(
                f"{variant_id}: {flank} bp before the position are before the chromosome"
            )
        from alphagenome.data import genome

        ism_interval = genome.Interval(chrom, start, pos + flank)
        interval = genome.Interval(chrom, pos - 1, pos).resize(self.ism_length)
        groups = _request(
            "the request for the in silico mutagenesis",
            lambda: self.client.score_ism_variants(
                interval,
                ism_interval,
                [self.scorers[scorer]],
                progress_bar=False,
                max_workers=min(self.max_workers, _ISM_WORKERS),
                merge_stranded_gene_tracks=False,
            ),
        )
        out = np.full((ism_interval.width, 4), np.nan, dtype=np.float32)
        try:
            for group in groups:
                self._take_ism(out, group[0], scorer, size, layout, ism_interval.start, track_index)
        except Exception as error:
            failure = describe_error(error) if not isinstance(error, ResponseError) else str(error)
        else:
            return out
        raise LiveError(f"the response of the in silico mutagenesis cannot be read ({failure})")

    @staticmethod
    def _take_ism(
        out: NDArray[np.float32],
        data: Any,
        scorer: str,
        size: int,
        layout: Scorers,
        start: int,
        track_index: int,
    ) -> None:
        variant = data.uns["variant"]
        row = variant.position - 1 - start
        alt = "ACGT".find(variant.alternate_bases)
        if not 0 <= row < out.shape[0] or alt < 0:
            return
        check_track_order(scorer, data, layout.labels.get(scorer))
        out[row, alt] = anndata_to_block(scorer, data, size).raw[track_index]
        ref = "ACGT".find(variant.reference_bases)
        if ref >= 0:
            out[row, ref] = 0.0

    # -- prediction of the reference --------------------------------------------------------

    def predict_reference(
        self,
        chrom: str,
        center: int,
        ontology_curies: Sequence[str],
        width: int = 1_048_576,
    ) -> RefPrediction:
        """The predicted DNase and ATAC signal of the reference around ``center``.

        ``center`` is a 1-based position; the interval of ``width`` bp is centred on it,
        as for a variant, and may run past a chromosome end (see ``RefPrediction``). The
        tracks are those of ``ontology_curies`` that have a DNase or ATAC track; with none,
        ``tracks`` is empty and ``values`` has no column. Raises ``ValueError`` for a
        ``width`` that the client does not support or a malformed CURIE.
        """
        if width not in SUPPORTED_LENGTHS:
            raise ValueError(f"width {width} is not one of the lengths {SUPPORTED_LENGTHS}")
        from alphagenome.data import genome, ontology
        from alphagenome.models.v1 import dna_output

        curies = list(dict.fromkeys(ontology_curies))
        for curie in curies:
            ontology.from_curie(curie)  # ValueError for a malformed one
        interval = genome.Interval(chrom, center - 1, center).resize(width)
        parts: list[tuple[pl.DataFrame, NDArray[np.float32], int]] = []
        if curies:  # an empty list would ask for every term
            output = _request(
                "the request for the interval prediction",
                lambda: self.client.predict_interval(
                    interval,
                    requested_outputs=[getattr(dna_output.OutputType, n) for n in _ACCESSIBILITY],
                    ontology_terms=curies,
                ),
            )
            for name in _ACCESSIBILITY:
                data = getattr(output, name.lower())
                if data is not None and data.values.shape[1]:
                    parts.append(_reference_part(name, data))
        return _reference(chrom, interval.start, interval.end, parts)


def _reference_part(name: str, data: Any) -> tuple[pl.DataFrame, NDArray[np.float32], int]:
    meta = data.metadata
    count = len(meta)
    tracks = pl.DataFrame(
        {
            "track_id": [str(v) for v in meta["name"]],
            "assay": [
                str(v) if isinstance(v, str) else name
                for v in (meta["Assay title"] if "Assay title" in meta else [None] * count)
            ],
            "ontology_curie": [
                str(v) if isinstance(v, str) else None
                for v in (meta["ontology_curie"] if "ontology_curie" in meta else [None] * count)
            ],
        },
        schema={"track_id": pl.String, "assay": pl.String, "ontology_curie": pl.String},
    )
    return tracks, np.asarray(data.values, dtype=np.float32), int(data.resolution)


def _reference(
    chrom: str,
    start: int,
    end: int,
    parts: list[tuple[pl.DataFrame, NDArray[np.float32], int]],
) -> RefPrediction:
    if not parts:
        empty = pl.DataFrame(
            schema={"track_id": pl.String, "assay": pl.String, "ontology_curie": pl.String}
        )
        return RefPrediction(chrom, start, end, 1, empty, np.zeros((end - start, 0), np.float32))
    resolutions = {resolution for _, _, resolution in parts}
    bins = {values.shape[0] for _, values, _ in parts}
    if len(resolutions) != 1 or len(bins) != 1:
        raise LiveError("the DNase and ATAC predictions differ in resolution or length")
    tracks = pl.concat([frame for frame, _, _ in parts])
    values = np.concatenate([values for _, values, _ in parts], axis=1).astype(np.float32)
    return RefPrediction(chrom, start, end, resolutions.pop(), tracks, values)


def _recommended_scorers() -> dict[str, Any]:
    """The client's recommended variant scorers for humans, under the names of the Atlas adapter."""
    from alphagenome.models.v1 import organism, variant_scorers

    human = variant_scorers.get_recommended_scorers(organism.Organism.HOMO_SAPIENS)
    return {
        name: scorer
        for name in SCORER_OUTPUT_TYPE
        if (scorer := variant_scorers.RECOMMENDED_VARIANT_SCORERS.get(name)) is not None
        and scorer in human
    }


# -- live fill ----------------------------------------------------------------------------


@dataclass(frozen=True)
class _Plan:
    """How the tracks of a live scorer become those of the main table."""

    table: TrackTable
    # Per scorer of the main table: for each of its track indices the live track index,
    # or None where the live backend has no such scorer.
    source: dict[str, NDArray[np.int64] | None]
    sizes: dict[str, int]


def conform(live: TrackTable, main: TrackTable) -> _Plan:
    """How to present ``live`` in the tracks of ``main``.

    For every scorer of ``main`` that ``live`` has, the tracks have to be the same set,
    identified by name and strand; another order is put right. A scorer that ``live`` lacks
    (the AVI ones) is kept and gets NaN. Raises ``ValueError`` in words that name the scorer
    if a shared scorer disagrees, or if the two have no scorer in common.
    """
    source: dict[str, NDArray[np.int64] | None] = {}
    sizes: dict[str, int] = {}
    shared = 0
    for scorer in main.frame["scorer"].unique(maintain_order=True):
        mine = main.frame.filter(pl.col("scorer") == scorer).sort("track_index")
        theirs = live.frame.filter(pl.col("scorer") == scorer).sort("track_index")
        sizes[str(scorer)] = mine.height
        if theirs.is_empty():
            source[str(scorer)] = None
            continue
        shared += 1
        wanted = list(zip(mine["track_id"], mine["strand"], strict=True))
        have = list(zip(theirs["track_id"], theirs["strand"], strict=True))
        if sorted(wanted) != sorted(have) or (len(set(wanted)) != len(wanted) and wanted != have):
            raise ValueError(
                f"scorer {scorer} has {len(have)} tracks in the live backend and {len(wanted)} in "
                "the main table, and they are not the same by name and strand"
            )
        place = {key: j for j, key in enumerate(have)}
        duplicated = len(place) != len(have)  # the same order then, by the check above
        order = np.empty(len(wanted), dtype=np.int64)
        for k, key in enumerate(wanted):
            order[int(mine["track_index"][k])] = int(
                theirs["track_index"][k if duplicated else place[key]]
            )
        source[str(scorer)] = order
    if not shared:
        raise ValueError("no scorer of the main table is a scorer of the live backend")
    return _Plan(main, source, sizes)


class LiveFill:
    """A ``SequenceBackend`` that presents ``live`` in the track table ``table`` of another backend.

    It is what ``run_lookup`` takes as ``live_fill``. Nothing is sent, and the live backend
    is not asked for its tracks, until the first variant: a run that has nothing to fill in
    never connects. Then the tracks are compared (``conform``); if a scorer that both have
    disagrees, live fill is off: ``problem`` says why and every variant is answered
    ``not_in_backend``, without a scoring call. The same happens when the live backend cannot
    be reached, or refuses the key midway; the results that have arrived are kept.

    Its results are cached in the file ``cache_path`` under the identity of the live
    backend and the hash of ``table``, so that a later run does not ask again. Only ``ok``
    results are written; errors are not.
    """

    name = "live"
    has_avi = False
    model_version: str  # the live backend's, read when first needed: see ``__getattr__``

    def __init__(self, live: SequenceBackend, table: TrackTable, cache_path: Path) -> None:
        self.name = live.name
        self._live = live
        self._table = table
        self._path = cache_path
        self._plan: _Plan | None = None
        self._cache: LookupCache | None = None
        self.problem: str | None = None
        self.started = False
        self.requested = 0  # variants asked of the live backend
        self.cached = 0  # variants answered from the cache

    def __getattr__(self, name: str) -> str:
        """``model_version`` of the live backend, read when it is first needed.

        Not a property: ``SequenceBackend`` declares a plain attribute, and reading it can
        take a request for the tracks of the live backend.
        """
        if name == "model_version":
            return self._live.model_version
        raise AttributeError(name)

    def track_table(self) -> TrackTable:
        return self._table

    def close(self) -> None:
        """Write what is left of the cache; calling it again does nothing."""
        if self._cache is not None:
            self._cache.close()
            self._cache = None

    def score_variants(self, variant_ids: Sequence[str]) -> Iterator[VariantScores]:
        ids = list(variant_ids)
        if not ids:
            return
        if not self._start():
            yield from (VariantScores(variant_id, "not_in_backend") for variant_id in ids)
            return
        assert self._cache is not None and self._plan is not None
        found = self._cache.get_many(ids)
        self.cached += len(found)
        yield from found.values()
        missing = [variant_id for variant_id in ids if variant_id not in found]
        self.requested += len(missing)
        seen: set[str] = set()
        try:
            for scores in self._live.score_variants(missing):
                mapped = self._present(scores)
                seen.add(mapped.variant_id)
                self._cache.put(mapped)
                yield mapped
        except BackendAuthError:
            self.problem = "live fill is off: the live backend refused the credentials midway"
            log.warning(self.problem)
            yield from (
                VariantScores(variant_id, "not_in_backend")
                for variant_id in missing
                if variant_id not in seen
            )

    def _start(self) -> bool:
        if self.problem is not None:
            return False
        if self._plan is None:
            self.started = True
            try:
                self._plan = conform(self._live.track_table(), self._table)
                self._cache = LookupCache(
                    self._path, self._live.name, self._live.model_version, self._table.hash()
                )
            except ValueError as error:
                self.problem = f"live fill is off: {error}"
            except (BackendAuthError, LiveError) as error:  # words of this package
                self.problem = f"live fill is off: the live backend cannot be used ({error})"
            except Exception as error:
                failure = describe_error(error)
                self.problem = f"live fill is off: the live backend cannot be used ({failure})"
        if self.problem is not None:
            log.warning(self.problem)
        return self.problem is None

    def _present(self, scores: VariantScores) -> VariantScores:
        """A result of the live backend in the order and scorers of the main table."""
        assert self._plan is not None
        if scores.status != "ok":
            return scores
        by_scorer = {block.scorer: block for block in scores.blocks}
        blocks: list[ScorerBlock] = []
        for scorer, source in self._plan.source.items():
            size = self._plan.sizes[scorer]
            if source is None or scorer not in by_scorer:
                nan = np.full(size, np.nan, dtype=np.float32)
                blocks.append(ScorerBlock(scorer, nan, nan.copy()))
                continue
            block = by_scorer[scorer]
            quantile = None if block.quantile is None else block.quantile[source]
            blocks.append(ScorerBlock(scorer, block.raw[source], quantile))
        return VariantScores(scores.variant_id, "ok", tuple(blocks), avi=None)
