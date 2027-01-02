# pyright: reportMissingParameterType=false, reportUnknownParameterType=false
# pyright: reportUnknownArgumentType=false, reportUnknownVariableType=false
# pyright: reportOptionalMemberAccess=false, reportOperatorIssue=false
# pyright: reportOptionalSubscript=false
"""The live backend over the real ``DnaClient`` of ``alphagenome.models.v1``.

Only the service behind the client is made up (``tests/m2/stub_live.py``): the client's
own code builds the requests, reads the responses into AnnData and track data, and
retries. What the real service sends is not tested here.
"""

import logging
import re
from typing import Any

import grpc
import numpy as np
import pytest
from alphagenome.data import genome
from alphagenome.models.v1 import dna_client, variant_scorers

from epispectra.m2 import live as live_module
from epispectra.m2.backend import SCORER_OUTPUT_TYPE, BackendAuthError
from epispectra.m2.live import LiveBackend, LiveError, RefPrediction
from tests.m2.contract import check_backend_contract
from tests.m2.stub_live import (
    RESOLUTION,
    LiveService,
    Status,
    TrackSpec,
    default_tracks,
    reference_base,
    value,
)

# The client's own AnnData construction warns about the index that it passes in.
pytestmark = pytest.mark.filterwarnings("ignore::anndata.ImplicitModificationWarning")

KEY = "MADE-UP-KEY-5b3e"
ID = "chr1:5000:A:G"
MB = 2**20


def backend(service: LiveService | None = None, **options: Any) -> LiveBackend:
    service = service or LiveService()
    return LiveBackend(dna_client.DnaClient(channel=service.channel()), max_workers=2, **options)


def expected_block(key: str, scorer: str, strands: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """The reduced raw and quantile values of the made-up service, worked out apart from it."""
    gene_level = scorer in ("RNA_SEQ", "SPLICE_JUNCTIONS")
    rows = 3 if gene_level else 1
    genes = ("+", "-", ".")
    raw = np.array(
        [[value(key, scorer, r, t) for t in range(len(strands))] for r in range(rows)],
        dtype=np.float32,
    )
    quantile = raw / 4
    out_raw, out_quantile = [], []
    for t, strand in enumerate(strands):
        best = None
        for r in range(rows):
            opposed = gene_level and {genes[r], strand} == {"+", "-"}
            if opposed:
                continue
            if best is None or abs(quantile[r, t]) > abs(quantile[best, t]):
                best = r
        out_raw.append(np.nan if best is None else raw[best, t])
        out_quantile.append(np.nan if best is None else quantile[best, t])
    return np.array(out_raw, dtype=np.float32), np.array(out_quantile, dtype=np.float32)


# -- the track table, the scorers and the version -----------------------------------------


def test_track_table_comes_from_the_output_metadata_of_the_scorers_that_both_services_have():
    service = LiveService()
    be = backend(service)
    frame = be.track_table().frame
    # The scorers of the Atlas adapter that the service has tracks for, in its order.
    assert frame["scorer"].unique(maintain_order=True).to_list() == [
        name for name in SCORER_OUTPUT_TYPE if name in default_tracks()
    ]
    atac = frame.filter(frame["scorer"] == "ATAC").sort("track_index")
    assert atac["track_id"].to_list() == ["ATAC track 0", "ATAC track 1"]
    assert atac["output_type"].unique().to_list() == ["accessibility"]
    assert atac["ontology_curie"].to_list() == ["CL:0000236", "CL:0000084"]
    assert atac["assay"].unique().to_list() == ["ATAC assay"]
    rna = frame.filter(frame["scorer"] == "RNA_SEQ").sort("track_index")
    assert rna["strand"].to_list() == ["+", "-", "+", "-"]
    # Junction metadata has no strand column.
    assert frame.filter(frame["scorer"] == "SPLICE_JUNCTIONS")["strand"].unique().to_list() == ["."]
    be.track_table()
    assert len(service.calls("GetMetadata")) == 1 and not service.calls("ScoreVariant")


def test_scorers_are_the_recommended_ones_for_the_scorers_that_the_atlas_adapter_uses():
    names = [n for n in SCORER_OUTPUT_TYPE if n in variant_scorers.RECOMMENDED_VARIANT_SCORERS]
    assert names == list(SCORER_OUTPUT_TYPE)  # every one of the ten has a recommended scorer
    service = LiveService()
    be = backend(service)
    assert list(be.scorers) == list(SCORER_OUTPUT_TYPE)
    assert all(be.scorers[n] is variant_scorers.RECOMMENDED_VARIANT_SCORERS[n] for n in names)
    assert not be.has_avi  # the v1 client has no AVI scorer
    list(be.score_variants([ID]))
    (request,) = service.calls("ScoreVariant")
    asked = [variant_scorers.RECOMMENDED_VARIANT_SCORERS[n] for n in default_tracks()]
    asked.sort(key=lambda s: list(SCORER_OUTPUT_TYPE).index(_name_of(s)))
    assert list(request.variant_scorers) == [s.to_proto() for s in asked]
    assert request.merge_stranded_gene_tracks is False
    variant = genome.Variant("chr1", 5000, "A", "G")
    assert genome.Interval.from_proto(request.interval) == variant.reference_interval.resize(MB)
    assert genome.Interval.from_proto(request.interval).width == MB


def _name_of(scorer: Any) -> str:
    return next(n for n, s in variant_scorers.RECOMMENDED_VARIANT_SCORERS.items() if s is scorer)


def test_model_version_format_and_what_changes_it(monkeypatch):
    version = backend().model_version
    assert re.fullmatch(r"live-[0-9a-f]{12}-r\d+", version)
    assert backend().model_version == version
    assert version.endswith(f"-r{live_module.RULE_VERSION}")
    other_tracks = default_tracks() | {"ATAC": [TrackSpec("ATAC x", ".", "CL:0000236", "B cell")]}
    changed = {
        "tracks": backend(LiveService(tracks=other_tracks)).model_version,
        "length": backend(sequence_length=2**17).model_version,
        "requested model": backend(model="fold_0").model_version,
    }
    assert version not in changed.values() and len(set(changed.values())) == 3
    monkeypatch.setattr(live_module, "RULE_VERSION", live_module.RULE_VERSION + 1)
    assert backend().model_version.endswith(f"-r{live_module.RULE_VERSION}")
    assert backend().model_version != version


def test_the_requested_model_version_is_sent():
    service = LiveService()
    be = LiveBackend(
        dna_client.DnaClient(
            channel=service.channel(), model_version=dna_client.ModelVersion.FOLD_1
        ),
        max_workers=1,
        model="fold_1",
    )
    list(be.score_variants([ID]))
    assert service.calls("ScoreVariant")[0].model_version == "FOLD_1"


# -- scoring --------------------------------------------------------------------------------


def test_adapter_meets_the_contract():
    be = backend()
    check_backend_contract(be, [f"chr1:{1000 + i}:A:G" for i in range(12)] + ["chr2:77:AT:A"])


def test_values_are_reduced_per_track_and_opposed_strands_are_masked():
    be = backend()
    (result,) = be.score_variants([ID])
    blocks = {b.scorer: b for b in result.blocks}
    table = be.track_table().frame
    for scorer in default_tracks():
        strands = table.filter(table["scorer"] == scorer).sort("track_index")["strand"].to_list()
        raw, quantile = expected_block(ID, scorer, strands)
        np.testing.assert_array_equal(blocks[scorer].raw, raw)
        np.testing.assert_array_equal(blocks[scorer].quantile, quantile)
    assert result.avi is None and result.status == "ok"
    assert all(b.raw.dtype == np.float32 for b in result.blocks)


def test_every_variant_gets_one_result_and_failures_are_isolated():
    service = LiveService(
        raises={
            6: grpc.StatusCode.INVALID_ARGUMENT,
            7: grpc.StatusCode.DEADLINE_EXCEEDED,
            8: ValueError("text of the client"),
        }
    )
    ids = [f"chr1:{p}:A:G" for p in (5, 6, 7, 8, 9)]
    got = {s.variant_id: s for s in backend(service).score_variants(ids)}
    assert {v: s.status for v, s in got.items()} == {
        ids[0]: "ok",
        ids[1]: "error",  # a live model scores any variant: a refusal is a failure
        ids[2]: "error",
        ids[3]: "error",
        ids[4]: "ok",
    }
    assert "INVALID_ARGUMENT" in got[ids[1]].error and "DEADLINE_EXCEEDED" in got[ids[2]].error
    assert "ValueError" in got[ids[3]].error
    for scores in got.values():
        assert "text of the" not in (scores.error or "")
        assert scores.blocks == () or scores.status == "ok"


@pytest.mark.parametrize(
    "code", [grpc.StatusCode.UNAUTHENTICATED, grpc.StatusCode.PERMISSION_DENIED]
)
def test_a_refused_key_raises(code):
    service = LiveService(raises={10: code})
    with pytest.raises(BackendAuthError) as caught:
        list(backend(service).score_variants([f"chr1:{p}:A:G" for p in (9, 10, 11)]))
    assert code.name in str(caught.value) and "text of the service" not in str(caught.value)


def test_a_variant_that_is_not_an_id_or_not_bases_is_an_error_without_a_request():
    service = LiveService()
    got = list(backend(service).score_variants(["chr1:x:A:G", "chr1:7:A:Z", "chr1:0:A:G"]))
    assert [s.status for s in got] == ["error"] * 3
    assert not service.calls("ScoreVariant")


def test_a_response_without_a_finite_score_is_an_error():
    got = list(backend(LiveService(nan=set(default_tracks()))).score_variants([ID]))
    assert got[0].status == "error" and "no score" in got[0].error


def test_a_scorer_without_scores_gives_nan_and_the_others_stay():
    (got,) = backend(LiveService(nan={"DNASE"})).score_variants([ID])
    blocks = {b.scorer: b for b in got.blocks}
    assert got.status == "ok" and np.isnan(blocks["DNASE"].raw).all()
    assert np.isfinite(blocks["ATAC"].raw).all()


def test_tracks_in_another_order_than_the_metadata_are_an_error():
    (got,) = backend(LiveService(reverse={"ATAC"})).score_variants([ID])
    assert got.status == "error" and "ATAC" in got.error and "order" in got.error


def test_scoring_nothing_asks_for_nothing():
    service = LiveService()
    assert list(backend(service).score_variants([])) == []
    assert not service.requests


def test_a_broken_metadata_request_is_a_live_error_or_a_refused_key():
    with pytest.raises(BackendAuthError):
        backend(BrokenMetadata(Status(grpc.StatusCode.UNAUTHENTICATED))).track_table()
    with pytest.raises(LiveError, match="UNAVAILABLE") as caught:
        backend(BrokenMetadata(Status(grpc.StatusCode.UNAVAILABLE))).track_table()
    assert "text of the service" not in str(caught.value)


class BrokenMetadata(LiveService):
    def __init__(self, failure: BaseException) -> None:
        super().__init__()
        self.failure = failure

    def GetMetadata(self, request):
        raise self.failure
        yield  # pragma: no cover


# -- the client is made at the first request, from the key --------------------------------


@pytest.fixture
def made(monkeypatch):
    """``dna_client.create`` replaced by one that records its arguments and opens no channel."""
    service = LiveService()
    calls: list[tuple[str, Any]] = []

    def create(api_key, *, model_version=None, timeout=None, address=None):
        calls.append((api_key, timeout))
        return dna_client.DnaClient(channel=service.channel(), model_version=model_version)

    monkeypatch.setattr(dna_client, "create", create)
    monkeypatch.setenv("ALPHAGENOME_API_KEY", KEY)
    return service, calls


def test_from_env_opens_nothing_until_the_first_request(made):
    service, calls = made
    be = LiveBackend.from_env(max_workers=3)
    assert calls == [] and not service.requests
    be.track_table()
    be.track_table()
    assert calls == [(KEY, 300.0)]


def test_from_env_takes_the_timeout_and_the_variable(made, monkeypatch):
    _, calls = made
    monkeypatch.setenv("OTHER_KEY_VARIABLE", "made-up-other")
    LiveBackend.from_env(timeout=None, env="OTHER_KEY_VARIABLE").track_table()
    assert calls == [("made-up-other", None)]


def test_from_env_without_a_key_is_an_auth_error(monkeypatch):
    monkeypatch.delenv("ALPHAGENOME_API_KEY", raising=False)
    with pytest.raises(BackendAuthError, match="ALPHAGENOME_API_KEY"):
        LiveBackend.from_env()
    monkeypatch.setenv("ALPHAGENOME_API_KEY", "")
    with pytest.raises(BackendAuthError):
        LiveBackend.from_env()


def test_a_client_that_cannot_be_made_says_only_its_class(monkeypatch, caplog):
    monkeypatch.setenv("ALPHAGENOME_API_KEY", KEY)

    def create(api_key, **kwargs):
        raise TimeoutError(f"no channel for {api_key}")

    monkeypatch.setattr(dna_client, "create", create)
    with caplog.at_level(logging.DEBUG), pytest.raises(LiveError) as caught:
        LiveBackend.from_env().track_table()
    assert KEY not in str(caught.value) and "TimeoutError" in str(caught.value)
    assert caught.value.__cause__ is None and KEY not in "".join(
        f"{r.getMessage()}" for r in caplog.records
    )


def test_the_key_is_in_no_result_error_text_or_traceback(made):
    service, _calls = made
    service.raises = {5: RuntimeError(f"the key {KEY} failed"), 6: grpc.StatusCode.INTERNAL}
    be = LiveBackend.from_env(max_workers=2)
    got = list(be.score_variants([f"chr1:{p}:A:G" for p in (4, 5, 6)]))
    assert {s.variant_id: s.status for s in got} == {
        "chr1:4:A:G": "ok",
        "chr1:5:A:G": "error",
        "chr1:6:A:G": "error",
    }
    assert KEY not in repr(got) and KEY not in repr(vars(be))


# -- in silico mutagenesis -----------------------------------------------------------------


def expected_ism(pos: int, scorer: str, track: int, strands: list[str], flank: int = 10):
    out = np.zeros((2 * flank + 1, 4), dtype=np.float32)
    for k in range(-flank, flank + 1):
        ref = reference_base("chr1", pos + k)
        for j, alt in enumerate("ACGT"):
            if alt != ref:
                key = f"chr1:{pos + k}:{ref}:{alt}"
                out[k + flank, j] = expected_block(key, scorer, strands)[0][track]
    return out


def test_ism_is_the_raw_score_of_every_substitution_around_the_variant():
    service = LiveService()
    be = backend(service)
    got = be.ism(ID, "ATAC", 1)
    assert got.shape == (21, 4) and got.dtype == np.float32
    np.testing.assert_array_equal(got, expected_ism(5000, "ATAC", 1, [".", "."]))
    for k in range(-10, 11):  # the cell of the reference base is 0
        assert got[k + 10, "ACGT".index(reference_base("chr1", 5000 + k))] == 0
    requests = service.calls("ScoreIsmVariant")
    spans = sorted(
        (
            genome.Interval.from_proto(r.ism_interval).start,
            genome.Interval.from_proto(r.ism_interval).end,
        )
        for r in requests
    )
    assert spans == [(4989, 4999), (4999, 5009), (5009, 5010)]  # 0-based, the client's chunks of 10
    for r in requests:
        assert genome.Interval.from_proto(r.interval) == genome.Interval("chr1", 4999, 5000).resize(
            MB
        )
        assert len(r.variant_scorers) == 1 and r.merge_stranded_gene_tracks is False
        assert not r.HasField("interval_variant")
        assert (
            r.variant_scorers[0] == variant_scorers.RECOMMENDED_VARIANT_SCORERS["ATAC"].to_proto()
        )


def test_ism_flank_and_an_indel_position():
    got = backend().ism("chr1:5000:AT:A", "DNASE", 0, flank=3)
    assert got.shape == (7, 4)
    np.testing.assert_array_equal(got, expected_ism(5000, "DNASE", 0, [".", ".", "."], flank=3))


def test_ism_of_a_gene_level_scorer_reduces_rows_like_the_variant_scores():
    strands = ["+", "-", "+", "-"]
    np.testing.assert_array_equal(
        backend().ism(ID, "RNA_SEQ", 2, flank=2), expected_ism(5000, "RNA_SEQ", 2, strands, flank=2)
    )


def test_ism_leaves_a_missing_value_nan():
    got = backend(LiveService(omit_ism={5003})).ism(ID, "ATAC", 0)
    assert np.isnan(got[13]).all() and np.isfinite(np.delete(got, 13, axis=0)).all()


def test_ism_of_a_scorer_all_nan_is_nan_except_the_reference_cells():
    got = backend(LiveService(nan={"ATAC"})).ism(ID, "ATAC", 0, flank=1)
    assert np.isnan(got).sum() == 3 * 3 and (got == 0).sum() == 3


@pytest.mark.parametrize(
    ("variant", "scorer", "track"),
    [
        ("chr1:5:A:G", "ATAC", 0),
        (ID, "CAGE", 0),
        (ID, "ATAC", 2),
        (ID, "ATAC", -1),
        ("x:y", "ATAC", 0),
    ],
)
def test_ism_rejects_what_it_cannot_ask_for_without_a_request(variant, scorer, track):
    service = LiveService()
    be = backend(service)
    be.track_table()
    with pytest.raises(ValueError):
        be.ism(variant, scorer, track)
    assert not service.calls("ScoreIsmVariant")


def test_ism_failures_say_only_the_class_and_a_refused_key_raises():
    with pytest.raises(LiveError) as caught:
        backend(LiveService(fail_ism=grpc.StatusCode.INTERNAL)).ism(ID, "ATAC", 0)
    assert "INTERNAL" in str(caught.value) and "text of the service" not in str(caught.value)
    with pytest.raises(BackendAuthError):
        backend(LiveService(fail_ism=grpc.StatusCode.UNAUTHENTICATED)).ism(ID, "ATAC", 0)


# -- the prediction of the reference -------------------------------------------------------


def test_predict_reference_gives_the_accessibility_tracks_of_the_terms():
    service = LiveService()
    pred = backend(service).predict_reference(
        "chr1", 1_000_000, ["CL:0000236", "CL:0000084", "CL:0000236"], width=2**17
    )
    assert isinstance(pred, RefPrediction)
    assert (pred.chrom, pred.start, pred.end, pred.resolution) == (
        "chr1",
        1_000_000 - 2**16,
        1_000_000 + 2**16,
        RESOLUTION,
    )
    assert pred.tracks.columns == ["track_id", "assay", "ontology_curie"]
    assert pred.tracks["assay"].to_list() == ["DNASE assay"] * 2 + ["ATAC assay"] * 2
    assert pred.tracks["ontology_curie"].to_list() == ["CL:0000236", "CL:0000084"] * 2
    assert pred.values.shape == (2**17 // RESOLUTION, 4) and pred.values.dtype == np.float32
    assert pred.values[5, 2] == pytest.approx(5 * 0.01 + 1)  # the first ATAC track
    (request,) = service.calls("PredictInterval")
    assert [dna_client.OutputType(o).name for o in request.requested_outputs] == ["DNASE", "ATAC"]
    assert genome.Interval.from_proto(request.interval) == genome.Interval(
        "chr1", 999_999, 1_000_000
    ).resize(2**17)
    assert len(request.ontology_terms) == 2  # the client drops the repeated term


def test_predict_reference_at_the_start_of_a_chromosome_keeps_the_padded_interval():
    service = LiveService()
    pred = backend(service).predict_reference("chr1", 100, ["CL:0000236"], width=2**17)
    assert pred.start == 100 - 2**16 < 0 and pred.end - pred.start == 2**17
    assert (
        genome.Interval.from_proto(service.calls("PredictInterval")[0].interval).start == pred.start
    )


def test_predict_reference_default_width_is_one_megabase():
    service = LiveService()
    pred = backend(service).predict_reference("chr2", 3_000_000, ["CL:0000236"])
    assert pred.end - pred.start == MB and pred.values.shape[0] == MB // RESOLUTION


@pytest.mark.parametrize("curies", [["CL:0000999"], []])
def test_no_term_with_an_accessibility_track_gives_zero_tracks(curies):
    service = LiveService()
    pred = backend(service).predict_reference("chr1", 1_000_000, curies, width=2**17)
    assert pred.tracks.height == 0 and pred.tracks.columns == [
        "track_id",
        "assay",
        "ontology_curie",
    ]
    assert pred.values.shape[1] == 0 and pred.values.dtype == np.float32
    if not curies:
        assert not service.requests  # an empty list would ask for every term


def test_no_accessibility_track_in_the_response_gives_zero_tracks():
    pred = backend(LiveService(no_access=True)).predict_reference(
        "chr1", 1_000_000, ["CL:0000236"], width=2**17
    )
    assert pred.tracks.height == 0 and pred.values.shape[1] == 0


def test_predict_reference_rejects_a_width_the_client_does_not_support():
    service = LiveService()
    with pytest.raises(ValueError, match="width"):
        backend(service).predict_reference("chr1", 1_000_000, ["CL:0000236"], width=1000)
    assert not service.requests


def test_predict_reference_failures_say_only_the_class():
    with pytest.raises(LiveError) as caught:
        backend(LiveService(fail_predict=grpc.StatusCode.INTERNAL)).predict_reference(
            "chr1", 1_000_000, ["CL:0000236"], width=2**17
        )
    assert "INTERNAL" in str(caught.value) and "text of the service" not in str(caught.value)
    with pytest.raises(BackendAuthError):
        backend(LiveService(fail_predict=grpc.StatusCode.PERMISSION_DENIED)).predict_reference(
            "chr1", 1_000_000, ["CL:0000236"], width=2**17
        )
