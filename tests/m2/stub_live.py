"""A made-up gRPC service for the real ``DnaClient`` of ``alphagenome.models.v1``.

``FakeChannel`` stands in for ``grpc.Channel``, so that the client's own code builds
the requests, reads the responses into AnnData and track data, and retries: only the
service is made up and no connection is opened. The scores are numbers made up from
the variant and the scorer (``value``). Nothing here comes from the real service.
"""

import hashlib
import threading
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, cast

import grpc
import numpy as np
import pandas as pd
from alphagenome import tensor_utils
from alphagenome.data import genome, ontology, track_data
from alphagenome.interpretation import ism
from alphagenome.models.v1 import track_data_utils
from alphagenome.protos.v1 import dna_model_pb2, dna_model_service_pb2

_GENE_LEVEL = ("RNA_SEQ", "SPLICE_SITES", "SPLICE_SITE_USAGE", "SPLICE_JUNCTIONS")
_GENE_STRANDS = ("+", "-", ".")
CURIES = ("CL:0000236", "CL:0000084", "CL:0000182")  # the groups of the mini bundle
BIOSAMPLES = ("B cell", "T cell", "hepatocyte")
# The resolution of the interval predictions, coarser than the real one to keep them small.
RESOLUTION = 128


@dataclass(frozen=True)
class TrackSpec:
    name: str
    strand: str
    curie: str
    biosample: str


def default_tracks() -> dict[str, list[TrackSpec]]:
    """ATAC, DNASE, RNA_SEQ (two strands) and SPLICE_JUNCTIONS, as the service might list them."""
    tracks: dict[str, list[TrackSpec]] = {}
    for scorer, count in (("ATAC", 2), ("DNASE", 3), ("RNA_SEQ", 4), ("SPLICE_JUNCTIONS", 2)):
        stranded = scorer == "RNA_SEQ"
        tracks[scorer] = [
            TrackSpec(
                f"{scorer} track {i // 2 if stranded else i}",
                "+-"[i % 2] if stranded else ".",
                CURIES[i % 3],
                BIOSAMPLES[i % 3],
            )
            for i in range(count)
        ]
    return tracks


def like_fake_backend(per_scorer: int = 6) -> dict[str, list[TrackSpec]]:
    """Tracks named as ``FakeBackend`` names its own, so that the two tables agree."""
    names = ("ATAC", "DNASE", "CHIP_HISTONE", "CHIP_TF", "RNA_SEQ", "CAGE", "PROCAP")
    names += ("SPLICE_SITES", "SPLICE_SITE_USAGE", "SPLICE_JUNCTIONS")
    return {
        scorer: [
            TrackSpec(f"{scorer}:{i}", ".", CURIES[i % 3], BIOSAMPLES[i % 3])
            for i in range(per_scorer)
        ]
        for scorer in names
    }


def value(key: str, scorer: str, row: int, track: int) -> float:
    """The raw score of a scorer, row and track for ``key``; the quantile is a quarter of it."""
    digest = hashlib.sha256(f"{key}|{scorer}|{row}|{track}".encode()).digest()
    return round(int.from_bytes(digest[:4], "big") / 2**32 * 6 - 3, 4)


def reference_base(chrom: str, position: int) -> str:
    """The base at the 1-based ``position`` of the made-up genome."""
    return "ACGT"[(position + len(chrom)) % 4]


class Status(grpc.RpcError):
    """The error of a call, with the methods that the client reads."""

    def __init__(self, code: grpc.StatusCode) -> None:
        super().__init__()
        self._code = code

    def code(self) -> grpc.StatusCode:
        return self._code

    def details(self) -> str:
        return "text of the service"


grpc.Call.register(Status)


class FakeChannel:
    """The two kinds of call that the client's stub makes, served by ``service``."""

    def __init__(self, service: "LiveService") -> None:
        self.service = service

    def stream_stream(self, path: str, *args: Any, **kwargs: Any) -> Callable[..., Any]:
        name = path.rsplit("/", 1)[1]  # looked up at the call: the stub makes all six

        def call(requests: Any, metadata: Any = None) -> Any:
            return getattr(self.service, name)(list(requests))

        return call

    def unary_stream(self, path: str, *args: Any, **kwargs: Any) -> Callable[..., Any]:
        name = path.rsplit("/", 1)[1]

        def call(request: Any, metadata: Any = None) -> Any:
            return getattr(self.service, name)(request)

        return call


@dataclass
class LiveService:
    """What the client calls: metadata, variant scores, ISM scores and interval predictions.

    ``raises`` maps the position of a variant to the error of ``ScoreVariant`` for it; an
    exception that is not a gRPC error is raised as it is. ``omit_ism`` lists positions whose
    ISM variants the response leaves out, ``nan`` the scorers whose scores are all NaN,
    ``reverse`` the scorers whose response lists its tracks in the other order, ``no_access``
    makes interval predictions answer with no track. ``requests`` records what was asked.
    """

    tracks: Mapping[str, Sequence[TrackSpec]] = field(default_factory=default_tracks)
    raises: Mapping[int, BaseException | grpc.StatusCode] = field(default_factory=dict)
    omit_ism: Collection[int] = ()
    nan: Collection[str] = ()
    reverse: Collection[str] = ()
    no_access: bool = False
    fail_ism: BaseException | grpc.StatusCode | None = None
    fail_predict: BaseException | grpc.StatusCode | None = None
    requests: list[Any] = field(default_factory=list)

    def __post_init__(self) -> None:
        self._lock = threading.Lock()

    def calls(self, kind: str) -> list[Any]:
        """The requests of a method, ``ScoreVariant`` for example."""
        return [request for name, request in self.requests if name == kind]

    def channel(self) -> grpc.Channel:
        return cast(grpc.Channel, FakeChannel(self))

    def _record(self, kind: str, request: Any) -> None:
        with self._lock:
            self.requests.append((kind, request))

    # -- metadata -----------------------------------------------------------------

    def GetMetadata(self, request: Any) -> Iterator[dna_model_service_pb2.MetadataResponse]:
        self._record("GetMetadata", request)
        out: list[dna_model_pb2.OutputMetadata] = []
        for scorer, specs in self.tracks.items():
            output_type = getattr(dna_model_pb2, f"OUTPUT_TYPE_{scorer}")
            if scorer == "SPLICE_JUNCTIONS":
                junctions = [
                    dna_model_pb2.JunctionMetadata(
                        name=s.name,
                        ontology_term=_term(s.curie),
                        biosample=_biosample(s),
                    )
                    for s in specs
                ]
                out.append(
                    dna_model_pb2.OutputMetadata(
                        output_type=output_type,
                        junctions=dna_model_pb2.JunctionsMetadata(metadata=junctions),
                    )
                )
            else:
                out.append(
                    dna_model_pb2.OutputMetadata(
                        output_type=output_type,
                        tracks=_tracks_proto(specs, assay=f"{scorer} assay"),
                    )
                )
        yield dna_model_service_pb2.MetadataResponse(output_metadata=out)

    # -- variant scores -----------------------------------------------------------

    def ScoreVariant(self, requests: list[Any]) -> Iterator[Any]:
        (request,) = requests
        self._record("ScoreVariant", request)
        position = request.variant.position
        if position in self.raises:
            _raise(self.raises[position])
        key = _variant_key(request.variant)
        yield from self._scores(
            request.variant_scorers,
            key,
            dna_model_service_pb2.ScoreVariantResponse,
            genome.Variant.from_proto(request.variant),
        )

    def ScoreIsmVariant(self, requests: list[Any]) -> Iterator[Any]:
        (request,) = requests
        self._record("ScoreIsmVariant", request)
        _raise(self.fail_ism)
        interval = genome.Interval.from_proto(request.ism_interval)
        sequence = "".join(
            reference_base(interval.chromosome, interval.start + i + 1)
            for i in range(interval.width)
        )
        for variant in ism.ism_variants(interval, sequence):
            if variant.position in self.omit_ism:
                continue
            yield from self._scores(
                request.variant_scorers,
                f"{variant.chromosome}:{variant.position}:{variant.reference_bases}:{variant.alternate_bases}",
                dna_model_service_pb2.ScoreIsmVariantResponse,
                variant,
            )

    def _scores(
        self, scorers: Sequence[Any], key: str, response_type: Any, variant: Any = None
    ) -> Iterator[Any]:
        for proto in scorers:
            scorer = _scorer_name(proto)
            specs = list(self.tracks.get(scorer, ()))
            if scorer in self.reverse:
                specs.reverse()
            rows = 3 if scorer in _GENE_LEVEL else 1
            raw = np.array(
                [[value(key, scorer, r, t) for t in range(len(specs))] for r in range(rows)],
                dtype=np.float32,
            )
            if scorer in self.nan:
                raw[:] = np.nan
            tensor, chunks = tensor_utils.pack_tensor(np.stack([raw, raw / 4]), bytes_per_chunk=0)
            genes = []
            if scorer in _GENE_LEVEL:
                genes = [
                    dna_model_pb2.GeneScorerMetadata(
                        gene_id=f"G{r}", strand=genome.Strand.from_str(_GENE_STRANDS[r]).to_proto()
                    )
                    for r in range(rows)
                ]
            metadata = dna_model_pb2.VariantMetadata(
                variant=variant.to_proto() if variant is not None else None,
                track_metadata=_tracks_proto(specs, assay=f"{scorer} assay").metadata,
                gene_metadata=genes,
            )
            yield response_type(
                output=dna_model_pb2.ScoreVariantOutput(
                    variant_data=dna_model_pb2.VariantData(values=tensor, metadata=metadata)
                )
            )
            for chunk in chunks:
                yield response_type(tensor_chunk=chunk)

    # -- interval prediction ------------------------------------------------------

    def PredictInterval(self, requests: list[Any]) -> Iterator[Any]:
        (request,) = requests
        self._record("PredictInterval", request)
        _raise(self.fail_predict)
        interval = genome.Interval.from_proto(request.interval)
        wanted = {ontology.from_proto(term).ontology_curie for term in request.ontology_terms}
        for output_type in request.requested_outputs:
            scorer = dna_model_pb2.OutputType.Name(output_type).removeprefix("OUTPUT_TYPE_")
            specs = [
                s
                for s in self.tracks.get(scorer, ())
                if (not wanted or s.curie in wanted) and not self.no_access
            ]
            bins = interval.width // RESOLUTION
            values = np.array(
                [[b * 0.01 + t + 1 for t in range(len(specs))] for b in range(bins)],
                dtype=np.float32,
            ).reshape(bins, len(specs))
            data = track_data.TrackData(
                values,
                pd.DataFrame(
                    {
                        "name": [s.name for s in specs],
                        "strand": [s.strand for s in specs],
                        "ontology_curie": [s.curie for s in specs],
                        "Assay title": [f"{scorer} assay"] * len(specs),
                    }
                ),
                resolution=RESOLUTION,
                interval=interval,
            )
            proto, chunks = track_data_utils.to_protos(data)
            yield dna_model_service_pb2.PredictIntervalResponse(
                output=dna_model_pb2.Output(output_type=output_type, track_data=proto)
            )
            for chunk in chunks:
                yield dna_model_service_pb2.PredictIntervalResponse(tensor_chunk=chunk)


def _raise(failure: BaseException | grpc.StatusCode | None) -> None:
    if isinstance(failure, grpc.StatusCode):
        raise Status(failure)
    if failure is not None:
        raise failure


def _variant_key(variant: Any) -> str:
    return f"{variant.chromosome}:{variant.position}:{variant.reference_bases}:{variant.alternate_bases}"


def _term(curie: str) -> dna_model_pb2.OntologyTerm:
    return ontology.from_curie(curie).to_proto()


def _biosample(spec: TrackSpec) -> dna_model_pb2.Biosample:
    return dna_model_pb2.Biosample(
        name=spec.biosample, type=dna_model_pb2.BIOSAMPLE_TYPE_PRIMARY_CELL
    )


def _tracks_proto(specs: Sequence[TrackSpec], assay: str) -> dna_model_pb2.TracksMetadata:
    return dna_model_pb2.TracksMetadata(
        metadata=[
            dna_model_pb2.TrackMetadata(
                name=s.name,
                strand=genome.Strand.from_str(s.strand).to_proto(),
                ontology_term=_term(s.curie),
                biosample=_biosample(s),
                assay=assay,
            )
            for s in specs
        ]
    )


def _scorer_name(proto: Any) -> str:
    """The scorer of a request by its requested output; the splice junction scorer has none."""
    kind = proto.WhichOneof("scorer")
    if kind == "splice_junction":
        return "SPLICE_JUNCTIONS"
    output = getattr(proto, kind).requested_output
    return dna_model_pb2.OutputType.Name(output).removeprefix("OUTPUT_TYPE_")
