# The test bodies from the task brief are kept verbatim and leave parameters unannotated.
# pyright: reportMissingParameterType=false, reportUnknownParameterType=false
# pyright: reportUnknownArgumentType=false, reportUnknownVariableType=false
# pyright: reportOptionalMemberAccess=false
"""The Atlas adapter against a stub client."""

import math
import subprocess
import sys
import threading
import traceback
from typing import Any

import grpc
import numpy as np
import pandas as pd
import pytest
from alphagenome.atlas import atlas

from epispectra.m2 import atlas as atlas_module
from epispectra.m2.atlas import (
    AVI_SCORER,
    RULE_VERSION,
    AtlasBackend,
    AtlasError,
    anndata_to_block,
    classify_error,
    measure_throughput,
    parse_variant_id,
)
from epispectra.m2.backend import SCORER_OUTPUT_TYPE, BackendAuthError
from tests.m2.contract import check_backend_contract
from tests.m2.stub_atlas import SERVICE_SCORERS, StubAtlasClient, StubStatus, make_anndata
from tests.m2.test_atlas_live import describe_responses

KEY = "FAKE-KEY-9d1c"
ID = "chr1:7:A:G"


def test_adapter_meets_contract_with_stub_client():
    be = AtlasBackend(StubAtlasClient(scorers={"DNASE": 5, "CHIP_TF": 7, "RNA_SEQ": 4}), max_workers=4)
    check_backend_contract(be, [f"chr1:{1000 + i}:A:G" for i in range(30)])
    assert be.track_table().frame["output_type"].unique().sort().to_list() == ["accessibility", "expression", "tf_binding"]


def test_gene_level_scorer_is_reduced_per_track():
    ad = make_anndata(x=[[0.1, -0.2], [0.5, 0.1], [-0.3, 0.4]], quantiles=[[0.2, -0.9], [0.8, 0.1], [-0.5, 0.3]])   # gene 3개 x track 2개
    b = anndata_to_block("RNA_SEQ", ad, 2)
    assert b.quantile.tolist() == pytest.approx([0.8, -0.9]) and b.raw.tolist() == pytest.approx([0.5, -0.2])


def test_block_without_quantile_layer():
    assert anndata_to_block("DNASE", make_anndata(x=[[1.0, 2.0]], quantiles=None), 2).quantile is None


def test_error_classification_and_isolation():
    assert [classify_error(e) for e in (ValueError("x"), PermissionError("x"), TimeoutError("x"), RuntimeError("x"))] == ["not_in_backend", "auth", "error", "error"]
    stub = StubAtlasClient(scorers={"DNASE": 5}, raises={"chr1:5:AT:A": ValueError("not found"), "chr1:6:A:G": TimeoutError("slow")})
    out = {s.variant_id: s.status for s in AtlasBackend(stub).score_variants(["chr1:5:AT:A", "chr1:6:A:G", "chr1:7:A:G"])}
    assert out == {"chr1:5:AT:A": "not_in_backend", "chr1:6:A:G": "error", "chr1:7:A:G": "ok"}
    with pytest.raises(BackendAuthError):
        list(AtlasBackend(StubAtlasClient(scorers={"DNASE": 5}, raises={"chr1:7:A:G": PermissionError("denied")})).score_variants(["chr1:7:A:G"]))


def test_key_handling(monkeypatch):
    monkeypatch.delenv("ALPHAGENOME_API_KEY", raising=False)
    with pytest.raises(BackendAuthError, match="ALPHAGENOME_API_KEY"):
        AtlasBackend.from_env()


def test_module_import_is_lazy():
    code = "import sys, epispectra.m2.atlas, epispectra.m2.lookup; print('alphagenome' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.strip() == "False"


# --- further rules ---------------------------------------------------------------


class _RpcFailure(grpc.RpcError):
    """An error of gRPC as the client passes it on, with text that must not get out."""

    def code(self) -> grpc.StatusCode:
        return grpc.StatusCode.RESOURCE_EXHAUSTED

    def __str__(self) -> str:
        return f"request with {KEY} was too large"


def _one(stub: StubAtlasClient, variant_id: str = ID, **options: Any):
    (scores,) = AtlasBackend(stub, **options).score_variants([variant_id])
    return scores


def _blocks(stub: StubAtlasClient, **options: Any):
    return {block.scorer: block for block in _one(stub, **options).blocks}


def _told(error: BaseException) -> str:
    """Everything that a caller can read from an exception, with its chain."""
    seen = [str(error), repr(error), "".join(traceback.format_exception(error))]
    assert error.__context__ is None and error.__cause__ is None
    return "\n".join(seen)


def test_only_the_scorers_that_are_used_are_requested() -> None:
    stub = StubAtlasClient(
        scorers={"DNASE": 2, "CONTACT_MAPS": 2, "ATAC_ACTIVE": 2, "AVI_SCORE": 1, "CAGE": 0}
    )
    backend = AtlasBackend(stub, avi_scorer=None)
    assert backend.has_avi is False
    assert stub.metadata_calls == 0  # without an AVI scorer that needs no request
    scores = _one(stub, avi_scorer=None)
    assert stub.requested == {("DNASE",)}
    assert [block.scorer for block in scores.blocks] == ["DNASE"] and scores.avi is None


def test_given_scorers_are_the_ones_requested() -> None:
    stub = StubAtlasClient(scorers={"DNASE": 2, "ATAC": 2, "CHIP_TF": 2})
    _one(stub, scorers=["CHIP_TF"])
    assert stub.requested == {("CHIP_TF",)}
    with pytest.raises(ValueError, match="RNA_SEQ"):
        AtlasBackend(stub, scorers=["RNA_SEQ"]).track_table()


def test_a_service_without_any_known_scorer_is_an_error() -> None:
    with pytest.raises(AtlasError, match="scorer"):
        AtlasBackend(StubAtlasClient(scorers={"CONTACT_MAPS": 2})).track_table()


def test_the_metadata_is_asked_for_once() -> None:
    stub = StubAtlasClient(scorers={"DNASE": 2})
    backend = AtlasBackend(stub)
    assert stub.metadata_calls == 0
    backend.track_table()
    assert backend.model_version
    list(backend.score_variants([ID]))
    list(backend.score_variants([ID]))
    assert stub.metadata_calls == 1


def test_the_track_table() -> None:
    stub = StubAtlasClient(scorers={"CHIP_TF": 2, "CHIP_HISTONE": 1, "DNASE": 1})
    extra = stub.metadata["DNASE"].track_metadata
    extra["biosample_name"] = None
    extra["ontology_curie"] = np.nan
    extra["gtex_tissue"] = "Liver"
    backend = AtlasBackend(stub)
    frame = backend.track_table().frame
    rows = {(row["scorer"], row["track_index"]): row for row in frame.to_dicts()}
    assert rows["CHIP_TF", 1] == {
        "scorer": "CHIP_TF",
        "track_index": 1,
        "track_id": "CHIP_TF track 1",
        "output_type": "tf_binding",
        "biosample": "T cell",
        "ontology_curie": "CL:0000084",
        "assay": "CHIP_TF assay",
        "target": "TF1",
        "strand": ".",
    }
    assert rows["CHIP_HISTONE", 0]["target"] == "H3K27ac"
    dnase = rows["DNASE", 0]
    assert (dnase["biosample"], dnase["ontology_curie"], dnase["target"]) == ("Liver", None, None)
    assert backend.model_version == f"atlas-{backend.track_table().hash()[:12]}-r{RULE_VERSION}"


def test_scores_are_passed_on_unchanged_and_in_track_order() -> None:
    stub = StubAtlasClient(scorers={"DNASE": 4})
    expected = stub.query_variant(_variant(ID), requested_scorers=["DNASE"])["DNASE"]
    block = _blocks(stub)["DNASE"]
    assert block.quantile is not None
    assert np.array_equal(block.raw, np.asarray(expected.X)[0])
    assert np.array_equal(block.quantile, expected.layers["quantiles"][0])


def _variant(variant_id: str):
    from alphagenome.data import genome

    return genome.Variant(*parse_variant_id(variant_id))


def test_a_scorer_that_returns_nothing_gets_a_block_of_nan() -> None:
    stub = StubAtlasClient(
        scorers={"DNASE": 5, "ATAC": 3, "RNA_SEQ": 4},
        omit={ID: ["ATAC"]},
        no_rows=["RNA_SEQ"],
    )
    blocks = _blocks(stub)
    for name, size in (("ATAC", 3), ("RNA_SEQ", 4)):
        assert blocks[name].raw.shape == (size,) and np.isnan(blocks[name].raw).all(), name
        quantile = blocks[name].quantile
        assert quantile is None or np.isnan(quantile).all(), name
    assert not np.isnan(blocks["DNASE"].raw).any()
    check_backend_contract(AtlasBackend(stub), [ID])


def test_rows_without_any_track_value_give_nan() -> None:
    block = anndata_to_block("RNA_SEQ", make_anndata(np.zeros((0, 3)), None), 3)
    assert block.raw.shape == (3,) and np.isnan(block.raw).all() and block.quantile is None


def test_a_wrong_number_of_tracks_is_refused() -> None:
    with pytest.raises(ValueError, match="DNASE"):
        anndata_to_block("DNASE", make_anndata([[1.0, 2.0]], None), 3)


def test_a_response_that_cannot_be_read_is_an_error_not_a_missing_variant() -> None:
    stub = StubAtlasClient(scorers={"DNASE": 5})
    original = stub.query_variant

    def short(variant, *, requested_scorers):
        response = dict(original(variant, requested_scorers=requested_scorers))
        response["DNASE"] = response["DNASE"][:, :4]
        return response

    stub.query_variant = short  # type: ignore[method-assign]
    scores = _one(stub)
    assert scores.status == "error" and "ValueError" in str(scores.error)


def test_tracks_in_another_order_than_the_metadata_are_an_error() -> None:
    stub = StubAtlasClient(scorers={"DNASE": 3})
    original = stub.query_variant

    def reversed_tracks(variant, *, requested_scorers):
        response = dict(original(variant, requested_scorers=requested_scorers))
        response["DNASE"] = response["DNASE"][:, ::-1]
        return response

    stub.query_variant = reversed_tracks  # type: ignore[method-assign]
    scores = _one(stub)
    assert scores.status == "error" and "DNASE" in str(scores.error)


def test_the_avi_scorer_is_the_one_of_the_service_by_default() -> None:
    assert AVI_SCORER == "AVI_SCORE"
    stub = StubAtlasClient()
    backend = AtlasBackend(stub)
    assert backend.has_avi is True
    (scores,) = backend.score_variants([ID])
    assert scores.avi is not None and scores.avi >= 0
    # The ten track scorers and AVI_SCORE: no feature scorer and no _ACTIVE twin.
    assert stub.requested == {(*SCORER_OUTPUT_TYPE, "AVI_SCORE")}


def test_the_default_without_the_scorer_in_the_metadata() -> None:
    backend = AtlasBackend(StubAtlasClient(scorers={"DNASE": 2}))
    assert backend.has_avi is False
    (scores,) = backend.score_variants([ID])
    assert scores.avi is None


def test_the_avi_scorer_can_be_turned_off() -> None:
    stub = StubAtlasClient(scorers={"DNASE": 2, "AVI_SCORE": 1})
    assert AtlasBackend(stub, avi_scorer=None).has_avi is False
    assert _one(stub, avi_scorer=None).avi is None


def test_the_track_table_of_the_metadata_of_the_service() -> None:
    stub = StubAtlasClient()
    backend = AtlasBackend(stub)
    frame = backend.track_table().frame
    sizes = dict(frame.group_by("scorer").len().iter_rows())
    assert sizes == {name: SERVICE_SCORERS[name] for name in SCORER_OUTPUT_TYPE}
    assert frame.height == 4870
    rows = {(row["scorer"], row["track_index"]): row for row in frame.to_dicts()}
    bare = rows["SPLICE_SITES", 1]  # a scorer with name and strand only
    assert bare == {
        "scorer": "SPLICE_SITES",
        "track_index": 1,
        "track_id": "SPLICE_SITES track 0",
        "output_type": "splicing",
        "biosample": None,
        "ontology_curie": None,
        "assay": "SPLICE_SITES",
        "target": None,
        "strand": "-",
    }
    assert rows["ATAC", 0]["biosample"] == "B cell" and rows["ATAC", 0]["target"] is None
    # The biosample name goes before the GTEx tissue.
    assert rows["RNA_SEQ", 1]["biosample"] == "T cell"
    assert rows["CHIP_TF", 2]["target"] == "TF2"
    assert rows["CHIP_HISTONE", 0]["target"] == "H3K27ac"
    assert not frame.select("track_id", "assay", "strand", "output_type").null_count().sum_horizontal()[0]
    check_backend_contract(backend, [ID, "chr1:8:AT:A"])


@pytest.mark.parametrize("code", [None, grpc.StatusCode.INVALID_ARGUMENT])
def test_a_refused_single_base_substitution_is_an_error(code: grpc.StatusCode | None) -> None:
    # The Atlas holds every substitution, so a refusal of one is a fault of the request.
    raised = ValueError("refused")  # with no cause, the stub gives it the status NOT_FOUND
    if code is not None:
        raised.__cause__ = StubStatus(code)
    scores = _one(StubAtlasClient(scorers={"DNASE": 2}, raises={ID: raised}))
    assert scores.status == "error" and "ValueError" in str(scores.error)
    assert "refused a single-base" in str(scores.error) and scores.blocks == ()


@pytest.mark.parametrize("variant_id", ["chr1:7:AT:A", "chr1:7:A:AT", "chr1:7:AT:GC"])
def test_a_refused_variant_of_another_kind_is_not_in_the_backend(variant_id: str) -> None:
    stub = StubAtlasClient(scorers={"DNASE": 2}, raises={variant_id: ValueError("not found")})
    assert _one(stub, variant_id).status == "not_in_backend"


def test_the_live_tests_can_describe_the_responses() -> None:
    stub = StubAtlasClient(no_rows=["SPLICE_SITES"], omit={ID: ["PROCAP"]})
    text = "\n".join(describe_responses(AtlasBackend(stub), [ID]))
    assert "DNASE: 1 row(s), 305 tracks, quantile layer: yes" in text
    assert "RNA_SEQ: 3 row(s), 371 tracks, quantile layer: yes" in text
    assert "SPLICE_SITES: 0 row(s), 2 tracks" in text
    assert "PROCAP: not in the response" in text
    assert "AVI_SCORE values: raw " in text and "quantile " in text


def test_the_configured_avi_scorer() -> None:
    stub = StubAtlasClient(scorers={"DNASE": 2, "SOME_AVI": 1})
    backend = AtlasBackend(stub, avi_scorer="SOME_AVI")
    assert backend.has_avi is True
    assert backend.track_table().frame["scorer"].unique().to_list() == ["DNASE"]
    (scores,) = backend.score_variants([ID])
    expected = stub.query_variant(_variant(ID), requested_scorers=["DNASE", "SOME_AVI"])
    assert scores.avi == pytest.approx(np.asarray(expected["SOME_AVI"].X).item())
    assert ("DNASE", "SOME_AVI") in stub.requested
    assert [block.scorer for block in scores.blocks] == ["DNASE"]
    check_backend_contract(backend, [ID, "chr1:8:A:G"])


def test_an_avi_scorer_that_the_service_lacks_gives_no_avi() -> None:
    backend = AtlasBackend(StubAtlasClient(scorers={"DNASE": 2}), avi_scorer="SOME_AVI")
    assert backend.has_avi is False


def test_an_avi_scorer_without_a_value_gives_none() -> None:
    stub = StubAtlasClient(scorers={"DNASE": 2, "SOME_AVI": 1}, omit={ID: ["SOME_AVI"]})
    assert _one(stub, avi_scorer="SOME_AVI").avi is None


def test_error_texts_hold_the_class_and_status_code_only() -> None:
    stub = StubAtlasClient(
        scorers={"DNASE": 2}, raises={ID: _RpcFailure(), "chr1:8:A:G": TimeoutError(KEY)}
    )
    out = {s.variant_id: s for s in AtlasBackend(stub).score_variants([ID, "chr1:8:A:G"])}
    assert "_RpcFailure" in str(out[ID].error) and "RESOURCE_EXHAUSTED" in str(out[ID].error)
    assert "TimeoutError" in str(out["chr1:8:A:G"].error)
    assert KEY not in repr(out)


def test_the_status_code_of_a_converted_error_is_named() -> None:
    error = TimeoutError(KEY)
    error.__cause__ = _RpcFailure()  # how the client raises what it converts
    scores = _one(StubAtlasClient(scorers={"DNASE": 2}, raises={ID: error}))
    assert "RESOURCE_EXHAUSTED" in str(scores.error) and KEY not in str(scores.error)


def test_a_refused_lookup_says_so_in_our_words() -> None:
    stub = StubAtlasClient(scorers={"DNASE": 2}, raises={ID: PermissionError(f"bad {KEY}")})
    with pytest.raises(BackendAuthError, match="PermissionError") as caught:
        list(AtlasBackend(stub).score_variants([ID]))
    assert KEY not in _told(caught.value)


def test_results_before_a_refusal_are_given_out() -> None:
    stub = StubAtlasClient(scorers={"DNASE": 2}, raises={ID: PermissionError("no")})
    results = []
    with pytest.raises(BackendAuthError):
        for scores in AtlasBackend(stub, max_workers=1).score_variants(["chr1:6:A:G", ID]):
            results.append(scores.variant_id)
    assert results == ["chr1:6:A:G"]


@pytest.mark.parametrize(
    ("raised", "expected"),
    [
        (PermissionError(KEY), BackendAuthError),
        (ValueError(KEY), AtlasError),
        (_RpcFailure(), AtlasError),
    ],
)
def test_a_failed_metadata_request(raised: Exception, expected: type[Exception]) -> None:
    backend = AtlasBackend(StubAtlasClient(scorers={"DNASE": 2}, metadata_raises=raised))
    with pytest.raises(expected, match="scorer metadata") as caught:
        backend.track_table()
    assert KEY not in _told(caught.value)


def test_a_variant_id_that_the_client_refuses_is_an_error_without_a_request() -> None:
    stub = StubAtlasClient(scorers={"DNASE": 2})
    bad = ["chr1:7:A:<DEL>", "chr1:x:A:G", "rs123"]
    out = {s.variant_id: s.status for s in AtlasBackend(stub).score_variants(bad)}
    assert out == dict.fromkeys(bad, "error") and stub.calls == []


def test_parse_variant_id() -> None:
    assert parse_variant_id("chr19:44908822:C:T") == ("chr19", 44908822, "C", "T")
    assert parse_variant_id("chrX:5:AT:A") == ("chrX", 5, "AT", "A")
    for text in ("chr1:5:A", "chr1:0:A:G", "chr1:x:A:G", ":5:A:G", "chr1:5::G", "chr1:5:A:G:T"):
        with pytest.raises(ValueError, match="variant"):
            parse_variant_id(text)


def test_a_result_is_given_out_while_another_is_still_in_flight() -> None:
    stub = StubAtlasClient(scorers={"DNASE": 2})
    release = threading.Event()
    original = stub.query_variant

    def slow_first(variant, *, requested_scorers):
        if variant.position == 1:
            assert release.wait(30), "the fast result was not given out"
        return original(variant, requested_scorers=requested_scorers)

    stub.query_variant = slow_first  # type: ignore[method-assign]
    results = AtlasBackend(stub, max_workers=2).score_variants(["chr1:1:A:G", "chr1:2:A:G"])
    assert next(results).variant_id == "chr1:2:A:G"
    release.set()
    assert next(results).variant_id == "chr1:1:A:G"


def test_lookups_run_side_by_side_up_to_max_workers() -> None:
    stub = StubAtlasClient(scorers={"DNASE": 2})
    together = threading.Barrier(3, timeout=30)
    lock, now, most = threading.Lock(), [0], [0]
    original = stub.query_variant

    def meet(variant, *, requested_scorers):
        with lock:
            now[0] += 1
            most[0] = max(most[0], now[0])
        together.wait()
        with lock:
            now[0] -= 1
        return original(variant, requested_scorers=requested_scorers)

    stub.query_variant = meet  # type: ignore[method-assign]
    ids = [f"chr1:{i}:A:G" for i in range(1, 10)]
    assert {s.status for s in AtlasBackend(stub, max_workers=3).score_variants(ids)} == {"ok"}
    assert most[0] == 3


def test_closing_the_results_drops_what_was_not_started() -> None:
    stub = StubAtlasClient(scorers={"DNASE": 2})
    results = AtlasBackend(stub, max_workers=2).score_variants(
        [f"chr1:{i}:A:G" for i in range(1, 101)]
    )
    next(results)
    results.close()  # type: ignore[attr-defined]  # what an interrupt does to the generator
    assert len(stub.calls) <= 8  # what was in flight, not the other ninety


def test_max_workers_has_to_be_positive() -> None:
    with pytest.raises(ValueError, match="max_workers"):
        AtlasBackend(StubAtlasClient(scorers={"DNASE": 2}), max_workers=0)


def test_from_env_connects_at_first_use_and_keeps_no_key(monkeypatch: pytest.MonkeyPatch) -> None:
    created: list[tuple[str, float | None]] = []
    stub = StubAtlasClient(scorers={"DNASE": 2})

    def create(api_key: str, *, timeout: float | None = None) -> StubAtlasClient:
        created.append((api_key, timeout))
        return stub

    monkeypatch.setattr(atlas, "create", create)
    monkeypatch.setenv("ALPHAGENOME_API_KEY", KEY)
    backend = AtlasBackend.from_env(max_workers=2, timeout=7.0)
    assert created == []
    assert KEY not in repr(backend) + repr(vars(backend)) + repr(vars(backend.client))
    assert backend.has_avi is False  # the stub lists no AVI scorer
    list(backend.score_variants([ID, "chr1:8:A:G"]))
    assert created == [(KEY, 7.0)]


def test_from_env_reads_the_named_variable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ALPHAGENOME_API_KEY", KEY)
    monkeypatch.delenv("OTHER_KEY", raising=False)
    with pytest.raises(BackendAuthError, match="OTHER_KEY"):
        AtlasBackend.from_env(env="OTHER_KEY")


def test_a_failure_to_connect_is_told_without_the_client_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def create(api_key: str, *, timeout: float | None = None) -> None:
        raise grpc.FutureTimeoutError(f"no channel for {api_key}")

    monkeypatch.setattr(atlas, "create", create)
    monkeypatch.setenv("ALPHAGENOME_API_KEY", KEY)
    with pytest.raises(AtlasError, match="FutureTimeoutError") as caught:
        AtlasBackend.from_env().track_table()
    assert KEY not in _told(caught.value)


def test_measure_throughput() -> None:
    backend = AtlasBackend(StubAtlasClient(scorers={"DNASE": 2}))
    rate = measure_throughput(backend, [f"chr1:{i}:A:G" for i in range(1, 21)])
    assert math.isfinite(rate) and rate > 0


@pytest.mark.parametrize("raised", [TimeoutError("x"), ValueError("x")])
def test_lookups_that_fail_give_no_throughput(raised: Exception) -> None:
    ids = [f"chr1:{i}:A:G" for i in range(1, 4)]
    stub = StubAtlasClient(scorers={"DNASE": 2}, raises=dict.fromkeys(ids, raised))
    with pytest.raises(AtlasError):
        measure_throughput(AtlasBackend(stub), ids)


def test_the_stub_metadata_has_the_columns_of_the_client() -> None:
    frame = StubAtlasClient(scorers={"DNASE": 2}).metadata["DNASE"].track_metadata
    assert isinstance(frame, pd.DataFrame) and {"name", "strand"} <= set(frame.columns)


# --- fix round 1 -------------------------------------------------------------------


@pytest.mark.parametrize("variant_id", [ID, "chr1:7:AT:A"])
def test_a_conversion_error_of_the_client_is_an_error(variant_id: str) -> None:
    # The client raises ValueError for a response that it cannot convert, with no gRPC
    # error as its cause; that is not the answer "not in the Atlas".
    stub = StubAtlasClient(
        scorers={"DNASE": 2}, conversion_errors={variant_id: ValueError(f"cannot reshape {KEY}")}
    )
    scores = _one(stub, variant_id)
    assert scores.status == "error" and "ValueError" in str(scores.error)
    assert KEY not in str(scores.error) and "reshape" not in str(scores.error)


@pytest.mark.parametrize(
    ("code", "status"),
    [
        (grpc.StatusCode.NOT_FOUND, "not_in_backend"),
        (grpc.StatusCode.INVALID_ARGUMENT, "not_in_backend"),
        (grpc.StatusCode.RESOURCE_EXHAUSTED, "error"),
        (grpc.StatusCode.INTERNAL, "error"),
    ],
)
def test_an_indel_is_absent_only_on_the_status_of_absence(
    code: grpc.StatusCode, status: str
) -> None:
    raised = ValueError("from the client")
    raised.__cause__ = StubStatus(code)
    stub = StubAtlasClient(scorers={"DNASE": 2}, raises={"chr1:7:AT:A": raised})
    assert _one(stub, "chr1:7:AT:A").status == status


def test_a_value_error_of_a_cause_that_is_not_a_grpc_error_is_an_error() -> None:
    raised = ValueError("from the client")
    raised.__cause__ = KeyError("x")
    stub = StubAtlasClient(scorers={"DNASE": 2}, raises={"chr1:7:AT:A": raised})
    assert _one(stub, "chr1:7:AT:A").status == "error"


def _all_scorers() -> list[str]:
    return list(SERVICE_SCORERS)


def test_a_response_without_any_requested_scorer_is_an_error() -> None:
    stub = StubAtlasClient(omit={ID: _all_scorers()})
    scores = _one(stub)
    assert scores.status == "error" and scores.blocks == ()
    assert "scorers" in str(scores.error)


def test_a_response_that_names_other_scorers_is_an_error() -> None:
    stub = StubAtlasClient()
    original = stub.query_variant

    def renamed(variant, *, requested_scorers):
        return {f"{k}_V2": v for k, v in original(variant, requested_scorers=requested_scorers).items()}

    stub.query_variant = renamed  # type: ignore[method-assign]
    assert _one(stub).status == "error"


def test_a_response_of_rows_without_tracks_values_is_an_error() -> None:
    stub = StubAtlasClient(no_rows=_all_scorers())
    assert _one(stub).status == "error"


def test_an_empty_response_is_never_cached_and_fails_the_trial() -> None:
    stub = StubAtlasClient(omit={ID: _all_scorers()})
    with pytest.raises(AtlasError, match="failed"):
        measure_throughput(AtlasBackend(stub), [ID])


def test_one_scorer_with_values_is_enough() -> None:
    stub = StubAtlasClient(omit={ID: [s for s in _all_scorers() if s != "DNASE"]})
    scores = _one(stub)
    assert scores.status == "ok"
    blocks = {b.scorer: b for b in scores.blocks}
    assert not np.isnan(blocks["DNASE"].raw).any() and np.isnan(blocks["ATAC"].raw).all()


def _gene_frames(genes: str, tracks: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    obs = pd.DataFrame({"gene_id": [f"G{i}" for i in range(len(genes))], "strand": list(genes)})
    var = pd.DataFrame(
        {"name": [f"t{i}" for i in range(len(tracks))], "strand": list(tracks)},
        index=pd.Index([str(i) for i in range(len(tracks))]),
    )
    return obs, var


def test_rows_of_a_gene_on_the_other_strand_are_left_out() -> None:
    nan = float("nan")
    obs, var = _gene_frames("+-+", "+-")
    ad = make_anndata(
        [[1, 0.1], [9, 2], [nan, nan]], [[0.2, 0.1], [0.99, 0.5], [nan, nan]], var=var, obs=obs
    )
    b = anndata_to_block("RNA_SEQ", ad, 2)
    assert b.raw.tolist() == pytest.approx([1, 2]) and b.quantile.tolist() == pytest.approx([0.2, 0.5])


def test_unstranded_tracks_and_genes_are_kept() -> None:
    obs, var = _gene_frames("+-.", "..")
    ad = make_anndata([[1, 0.1], [9, 2], [3, 8]], [[0.2, 0.1], [0.99, 0.5], [0.3, 0.8]], var=var, obs=obs)
    b = anndata_to_block("RNA_SEQ", ad, 2)
    assert b.quantile.tolist() == pytest.approx([0.99, 0.8])
    obs, var = _gene_frames("+-", "+.")
    ad = make_anndata([[1, 0.1], [9, 2]], [[0.2, 0.1], [0.99, 0.5]], var=var, obs=obs)
    assert anndata_to_block("RNA_SEQ", ad, 2).quantile.tolist() == pytest.approx([0.2, 0.5])


def test_nothing_is_left_out_without_a_strand_of_the_genes() -> None:
    _, var = _gene_frames("+-", "+-")
    obs = pd.DataFrame({"gene_id": ["G0", "G1"]})
    ad = make_anndata([[1, 0.1], [9, 2]], [[0.2, 0.1], [0.99, 0.5]], var=var, obs=obs)
    assert anndata_to_block("RNA_SEQ", ad, 2).quantile.tolist() == pytest.approx([0.99, 0.5])
    ad = make_anndata([[1, 0.1], [9, 2]], [[0.2, 0.1], [0.99, 0.5]], var=var)
    assert anndata_to_block("RNA_SEQ", ad, 2).quantile.tolist() == pytest.approx([0.99, 0.5])


def test_a_track_of_the_other_strand_only_is_nan() -> None:
    obs, var = _gene_frames("-", "+-")
    ad = make_anndata([[1, 2]], [[0.2, 0.5]], var=var, obs=obs)
    b = anndata_to_block("RNA_SEQ", ad, 2)
    assert b.quantile is not None
    assert np.isnan(b.raw[0]) and np.isnan(b.quantile[0]) and b.raw[1] == 2


def test_the_model_version_holds_the_rule_version(monkeypatch: pytest.MonkeyPatch) -> None:
    first = AtlasBackend(StubAtlasClient(scorers={"DNASE": 2})).model_version
    monkeypatch.setattr(atlas_module, "RULE_VERSION", RULE_VERSION + 1)
    second = AtlasBackend(StubAtlasClient(scorers={"DNASE": 2})).model_version
    assert first.endswith(f"-r{RULE_VERSION}") and second.endswith(f"-r{RULE_VERSION + 1}")
    assert first[:-1 - len(str(RULE_VERSION))] == second[:-1 - len(str(RULE_VERSION + 1))]
    assert first != second
