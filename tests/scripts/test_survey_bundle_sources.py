"""Tests for scripts/v2/survey_bundle_sources.py. All answers are hand-made; no network."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import httpx
import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "v2" / "survey_bundle_sources.py"


def _load_script() -> ModuleType:
    """Load the script by path: ``scripts/`` is not a package."""
    spec = importlib.util.spec_from_file_location("survey_bundle_sources", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look their module up here
    spec.loader.exec_module(module)
    return module


survey: Any = _load_script()


def _client(handler: Any) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler), follow_redirects=True)


def _file(size: int | None, dataset: str, **extra: Any) -> dict[str, Any]:
    row: dict[str, Any] = {"dataset": dataset, "biosample_ontology": {"term_name": "K562"}}
    if size is not None:
        row["file_size"] = size
    row.update(extra)
    return row


def test_encode_url_keeps_order_repeats_and_escapes() -> None:
    url = survey.encode_url([("type", "File"), ("field", "a.b"), ("field", "c"), ("q", "x y+z")])
    assert url == (
        "https://www.encodeproject.org/search/?type=File&field=a.b&field=c&q=x+y%2Bz&format=json"
    )


def test_summarise_files_sums_sizes_and_picks_one_per_experiment() -> None:
    payload = {
        "total": 5,
        "@graph": [
            _file(10, "e1", biological_replicates=[1]),
            _file(20, "e1", biological_replicates=[1, 2]),
            _file(50, "e2", biological_replicates=[1, 2]),
            _file(5, "e2", preferred_default=True, biological_replicates=[1]),
            _file(None, "e3", biosample_ontology=[{"term_name": "HepG2"}]),
        ],
    }
    got = survey.summarise_files(payload)
    assert got["total"] == 5
    assert got["returned"] == 5
    assert got["bytes"] == 85
    assert got["without_size"] == 1
    assert got["experiments"] == 3
    assert got["biosample_terms"] == 2
    assert got["preferred_default"] == {"files": 1, "bytes": 5}
    # e1: most replicates (20); e2: the preferred file (5); e3: no size (0).
    assert got["one_per_experiment"] == {"files": 3, "bytes": 25}


def test_summarise_files_flags_a_cut_off_answer() -> None:
    assert survey.summarise_files({"total": 3, "@graph": [_file(1, "e1")]})["truncated"] is True
    assert survey.summarise_files({"total": 1, "@graph": [_file(1, "e1")]})["truncated"] is False


def test_summarise_annotations_groups_released_grch38_files() -> None:
    def f(accession: str, size: int, **extra: Any) -> dict[str, Any]:
        base = {
            "accession": accession,
            "file_size": size,
            "assembly": "GRCh38",
            "status": "released",
            "output_type": "thresholded element gene links",
        }
        return {**base, **extra}

    payload = {
        "total": 2,
        "@graph": [
            {
                "accession": "A1",
                "biosample_ontology": {"term_name": "K562"},
                "files": [
                    f("F1", 7, preferred_default=True),
                    f("F2", 11),
                    f("F3", 1000, assembly="hg19"),
                    f("F4", 1000, status="archived"),
                ],
            },
            {"accession": "A2", "files": [f("F5", 3, preferred_default=True)]},
        ],
    }
    got = survey.summarise_annotations(payload)
    assert got["total"] == 2
    assert got["biosample_terms"] == 1
    assert got["groups"] == {
        "thresholded element gene links, preferred_default": {"files": 2, "bytes": 10},
        "thresholded element gene links, other": {"files": 1, "bytes": 11},
    }
    assert [row["accession"] for row in got["files"]] == ["F1", "F2", "F5"]


@pytest.mark.parametrize(
    ("status", "headers", "expected"),
    [
        (200, {"content-length": "123", "last-modified": "Mon"}, (123, "Mon")),
        (206, {"content-range": "bytes 0-0/999", "content-length": "1"}, (999, None)),
        (206, {"content-range": "bytes 0-0/*", "content-length": "1"}, (None, None)),
        (404, {"content-length": "50"}, (None, None)),
        (200, {}, (None, None)),
    ],
)
def test_read_size(
    status: int, headers: dict[str, str], expected: tuple[int | None, str | None]
) -> None:
    assert survey.read_size(status, httpx.Headers(headers)) == expected


def test_probe_file_uses_head() -> None:
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.method)
        return httpx.Response(200, headers={"content-length": "42"})

    got = survey.probe_file(_client(handler), survey.FileSource("c", "n", "https://x.test/a.gz"))
    assert seen == ["HEAD"]
    assert (got["status"], got["bytes"], got["error"]) == (200, 42, None)


def test_probe_file_falls_back_to_one_byte_and_drops_the_signed_query() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "x.test":
            return httpx.Response(307, headers={"location": "https://s3.test/a?Signature=zz"})
        if request.method == "HEAD":
            return httpx.Response(403)
        assert request.headers["range"] == "bytes=0-0"
        return httpx.Response(206, headers={"content-range": "bytes 0-0/77"}, content=b"x")

    got = survey.probe_file(_client(handler), survey.FileSource("c", "n", "https://x.test/a.gz"))
    assert (got["status"], got["bytes"], got["method"]) == (206, 77, "GET range")
    assert got["final_url"] == "https://s3.test/a"


def test_probe_file_head_only_never_sends_get() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "HEAD"
        return httpx.Response(405)

    source = survey.FileSource("c", "n", "https://x.test/a.gz", head_only=True)
    got = survey.probe_file(_client(handler), source)
    assert (got["status"], got["bytes"]) == (405, None)
    assert got["error"] is not None


def test_main_writes_report_exits_zero_and_lists_failures(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "www.encodeproject.org" and request.url.path == "/search/":
            return httpx.Response(200, json={"total": 0, "@graph": []})
        if request.url.host == "hgdownload.soe.ucsc.edu":
            raise httpx.ConnectError("refused", request=request)
        return httpx.Response(200, headers={"content-length": "5"})

    out = tmp_path / "sub" / "report.json"
    assert survey.main(["--out", str(out)], transport=httpx.MockTransport(handler)) == 0
    report = json.loads(out.read_text())
    assert len(report["files"]) == len(survey.FILE_SOURCES)
    assert len(report["queries"]) == len(survey.ENCODE_QUERIES)
    assert report["failed"] == [
        s.name for s in survey.FILE_SOURCES if "hgdownload.soe.ucsc.edu" in s.url
    ]
    assert report["failed"]


def test_main_survives_a_query_that_is_not_json(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"content-length": "5"}, text="<html>")

    out = tmp_path / "report.json"
    assert survey.main(["--out", str(out)], transport=httpx.MockTransport(handler)) == 0
    report = json.loads(out.read_text())
    assert set(report["failed"]) >= {q.name for q in survey.ENCODE_QUERIES}


@pytest.mark.parametrize(
    ("payload", "reason"),
    [
        ({"total": 2, "@graph": [{"dataset": "e1", "file_size": 1}]}, "1 of 2 rows"),
        ({"total": 1, "@graph": [{"dataset": "e1"}]}, "without a size"),
        (
            {
                "total": 1,
                "@graph": [{"files": [{"assembly": "GRCh38", "status": "released"}]}],
            },
            "without a size",
        ),
    ],
)
def test_main_lists_a_partial_answer_as_failed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], payload: dict[str, Any], reason: str
) -> None:
    kind = "annotations" if "files" in payload["@graph"][0] else "files"

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/search/":
            return httpx.Response(200, json=payload)
        return httpx.Response(200, headers={"content-length": "5"})

    out = tmp_path / "report.json"
    assert survey.main(["--out", str(out)], transport=httpx.MockTransport(handler)) == 0
    report = json.loads(out.read_text())
    records = {r["name"]: r for r in report["queries"]}
    printed = capsys.readouterr().out
    for query in (q for q in survey.ENCODE_QUERIES if q.kind == kind):
        assert f"failed: {query.name}" in printed
        assert query.name in report["failed"]
        assert reason in records[query.name]["error"]
        assert records[query.name]["summary"] is not None  # the partial numbers stay visible


def test_source_table_is_https_unique_and_requests_carry_no_credentials() -> None:
    names = [s.name for s in survey.FILE_SOURCES] + [q.name for q in survey.ENCODE_QUERIES]
    assert len(names) == len(set(names))
    assert all(s.url.startswith("https://") for s in survey.FILE_SOURCES)
    with survey.make_client() as client:
        assert client.headers["user-agent"] == "bundle-source-survey"
        assert client.headers["accept-encoding"] == "identity"
        assert "authorization" not in client.headers
