# pyright: reportMissingParameterType=false, reportUnknownParameterType=false
"""The adapter over the real ``AtlasClient``, with a made-up gRPC service behind it.

The client's own code builds the AnnData and converts the errors; only the service is
made up, so no connection is opened. What the real service sends is not tested here.
"""

import grpc
import numpy as np
import pytest
from alphagenome.atlas import atlas
from alphagenome.protos import atlas_service_pb2
from alphagenome.protos.v1 import dna_model_pb2

from epispectra.m2.atlas import AtlasBackend
from epispectra.m2.backend import BackendAuthError
from tests.m2.contract import check_backend_contract

# The client's own AnnData construction warns about the index that it passes in.
pytestmark = pytest.mark.filterwarnings("ignore::anndata.ImplicitModificationWarning")

_TRACKS = {"DNASE": 3, "RNA_SEQ": 2, "SPLICE_SITES": 2, "ATAC": 2, "AVI_SCORE": 1}
_BARE = ("SPLICE_SITES", "AVI_SCORE")  # name and strand only, as in the service


def _tracks(scorer: str) -> atlas_service_pb2.Metadata:
    if scorer in _BARE:
        bare = [
            dna_model_pb2.TrackMetadata(
                name=f"{scorer} {i}", strand=dna_model_pb2.STRAND_UNSTRANDED
            )
            for i in range(_TRACKS[scorer])
        ]
        return atlas_service_pb2.Metadata(tracks=dna_model_pb2.TracksMetadata(metadata=bare))
    tracks = [
        dna_model_pb2.TrackMetadata(
            name=f"{scorer} {i}",
            strand=dna_model_pb2.STRAND_UNSTRANDED,
            ontology_term=dna_model_pb2.OntologyTerm(
                ontology_type=dna_model_pb2.ONTOLOGY_TYPE_CL, id=236 + i
            ),
            biosample=dna_model_pb2.Biosample(
                name="B cell", type=dna_model_pb2.BIOSAMPLE_TYPE_PRIMARY_CELL
            ),
        )
        for i in range(_TRACKS[scorer])
    ]
    return atlas_service_pb2.Metadata(tracks=dna_model_pb2.TracksMetadata(metadata=tracks))


def _score(scorer: str, rows: int, fault: str | None = None) -> atlas_service_pb2.DenseVariantScore:
    """Quantiles 0.1, 0.2, ... over rows and tracks; the raw score is ten times that.

    ``fault`` "short" cuts 4 bytes off the payload, "tracks" states one track too many.
    """
    quantiles = (np.arange(rows * _TRACKS[scorer], dtype=np.float32) + 1) / 10
    metadata = [_tracks(scorer)]
    if fault == "tracks":
        _TRACKS[scorer] += 1
        try:
            metadata = [_tracks(scorer)]
        finally:
            _TRACKS[scorer] -= 1
    if scorer not in ("DNASE", "AVI_SCORE"):
        genes = [dna_model_pb2.GeneScorerMetadata(gene_id=f"G{i}") for i in range(rows)]
        metadata.append(
            atlas_service_pb2.Metadata(
                gene_scorers=atlas_service_pb2.GeneScorersMetadata(metadata=genes)
            )
        )
    return atlas_service_pb2.DenseVariantScore(
        variant_scorer=atlas_service_pb2.VariantScorerInfo(name=scorer),
        shape=[rows, _TRACKS[scorer]],
        scores=(quantiles * 10).tobytes()[: -4 if fault == "short" else None],
        calibrated_scores=quantiles.tobytes(),
        metadata=metadata,
    )


class _Status(grpc.RpcError):
    """An error of a call, with the two methods that the client reads."""

    def __init__(self, code: grpc.StatusCode) -> None:
        super().__init__()
        self._code = code

    def code(self) -> grpc.StatusCode:
        return self._code

    def details(self) -> str:
        return "text of the service"


# The client asserts that an error of a call is also a ``grpc.Call``.
grpc.Call.register(_Status)


class _Service:
    """The three methods of the stub of the service; ``errors`` maps a position to a code."""

    def __init__(
        self, errors: dict[int, grpc.StatusCode] | None = None, fault: str | None = None
    ) -> None:
        self.errors = errors or {}
        self.fault = fault

    def ListVariantScoresMetadata(self, request, metadata=None):
        return atlas_service_pb2.ListVariantScoresMetadataResponse(
            variant_scorer_metadata=[
                atlas_service_pb2.VariantScorerMetadata(
                    variant_scorer=atlas_service_pb2.VariantScorerInfo(name=name),
                    metadata=[_tracks(name)],
                )
                for name in _TRACKS
            ]
        )

    def GetDenseVariantScores(self, request, metadata=None):
        if request.variant.position in self.errors:
            raise _Status(self.errors[request.variant.position])
        # Two genes for RNA_SEQ, none for SPLICE_SITES and nothing at all for ATAC.
        return atlas_service_pb2.DenseVariantScores(
            variant=request.variant,
            scores=[
                _score("DNASE", 1, self.fault),
                _score("RNA_SEQ", 2),
                _score("SPLICE_SITES", 0),
                _score("AVI_SCORE", 1),
            ],
        )

    def ListDenseVariantScores(self, request, metadata=None):
        raise AssertionError("the adapter asks variant by variant")


def _backend(
    errors: dict[int, grpc.StatusCode] | None = None, fault: str | None = None
) -> AtlasBackend:
    return AtlasBackend(atlas.AtlasClient(_Service(errors, fault)), max_workers=2)  # pyright: ignore[reportArgumentType]


def test_the_scores_of_the_client_become_blocks() -> None:
    backend = _backend()
    check_backend_contract(backend, ["chr1:7:A:G", "chr1:8:AT:A"])
    (scores,) = backend.score_variants(["chr1:7:A:G"])
    assert scores.status == "ok", scores.error
    blocks = {block.scorer: block for block in scores.blocks}
    expected = {"DNASE": [0.1, 0.2, 0.3], "RNA_SEQ": [0.3, 0.4]}  # the larger gene
    for name, quantile in expected.items():
        found = blocks[name].quantile
        assert found is not None and found.tolist() == pytest.approx(quantile), name
        assert blocks[name].raw.tolist() == pytest.approx([10 * q for q in quantile]), name
    for name in ("SPLICE_SITES", "ATAC"):
        assert np.isnan(blocks[name].raw).all(), name
    table = backend.track_table().frame
    assert table["ontology_curie"].to_list()[:2] == ["CL:0000236", "CL:0000237"]
    assert table["biosample"].unique().sort().to_list() == [None, "B cell"]
    assert backend.has_avi and scores.avi == pytest.approx(1.0)
    assert "AVI_SCORE" not in table["scorer"].to_list()


@pytest.mark.parametrize(
    ("code", "status"),
    [
        (grpc.StatusCode.NOT_FOUND, "not_in_backend"),
        (grpc.StatusCode.INVALID_ARGUMENT, "not_in_backend"),
        (grpc.StatusCode.DEADLINE_EXCEEDED, "error"),
        (grpc.StatusCode.RESOURCE_EXHAUSTED, "error"),
        (grpc.StatusCode.UNAVAILABLE, "error"),
    ],
)
def test_the_status_codes_of_the_service(code: grpc.StatusCode, status: str) -> None:
    (scores,) = _backend({7: code}).score_variants(["chr1:7:AT:A"])
    assert scores.status == status
    assert "text of the service" not in str(scores.error)
    if status == "error":
        assert code.name in str(scores.error)
    # A substitution is never missing from the Atlas.
    (scores,) = _backend({7: code}).score_variants(["chr1:7:A:G"])
    assert scores.status == "error" and code.name in str(scores.error)


@pytest.mark.parametrize(
    "code", [grpc.StatusCode.UNAUTHENTICATED, grpc.StatusCode.PERMISSION_DENIED]
)
def test_a_refusal_of_the_service(code: grpc.StatusCode) -> None:
    with pytest.raises(BackendAuthError, match=code.name) as caught:
        list(_backend({7: code}).score_variants(["chr1:7:A:G"]))
    assert "text of the service" not in str(caught.value)


@pytest.mark.parametrize("fault", ["short", "tracks"])
def test_a_response_that_the_client_cannot_convert_is_an_error(fault: str) -> None:
    # The client's own conversion raises ValueError here, as it does for NOT_FOUND.
    for variant_id in ("chr1:7:A:G", "chr1:7:AT:A"):
        (scores,) = _backend(fault=fault).score_variants([variant_id])
        assert scores.status == "error", (variant_id, scores.status)
        assert scores.error and "ValueError" in scores.error
