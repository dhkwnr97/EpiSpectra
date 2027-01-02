# The test bodies from the task brief are kept verbatim and leave parameters unannotated.
# pyright: reportMissingParameterType=false, reportUnknownParameterType=false
"""Tests of hashes, stage records, the manifest and secret redaction."""

import dataclasses
import getpass
import hashlib
import json
import logging
import math
import re
import sys
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path, PurePath, PureWindowsPath
from typing import Any

import pytest

from epispectra.config import config_hash, load_config
from epispectra.provenance import (
    RedactingFormatter,
    StageRecord,
    build_manifest,
    make_run_id,
    make_stage_record,
    peak_rss_mb,
    redact,
    scrub,
    sha256_file,
    stage_is_fresh,
    write_stage_record,
)
from tests.conftest import write_cfg


def make_record(**fields: Any) -> StageRecord:
    """A stage record with neutral values for the fields a test does not care about."""
    defaults: dict[str, Any] = {
        "rows": {},
        "started": "2027-01-01T00:00:00Z",
        "finished": "2027-01-01T00:00:01Z",
        "seconds": 1.0,
        "max_rss_mb": 1.0,
        "warnings": [],
    }
    return StageRecord(**{**defaults, **fields})


def _strings(value: object) -> Iterator[str]:
    """Every string inside nested lists and dicts, the keys included."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for key, item in value.items():  # pyright: ignore[reportUnknownVariableType]
            yield from _strings(key)  # pyright: ignore[reportUnknownArgumentType]
            yield from _strings(item)  # pyright: ignore[reportUnknownArgumentType]
    elif isinstance(value, list):
        for item in value:  # pyright: ignore[reportUnknownVariableType]
            yield from _strings(item)  # pyright: ignore[reportUnknownArgumentType]


def _holds_home(text: str, home: PurePath | None = None) -> bool:
    """Whether a string of a JSON text holds the home path.

    The strings are looked at after parsing: JSON writes each backslash of a Windows path
    twice, so that the path is never found in the text itself.
    """
    home = Path.home() if home is None else home
    return any(form in s for s in _strings(json.loads(text)) for form in (str(home), home.as_posix()))


def test_the_check_for_the_home_path_sees_a_windows_path() -> None:
    home = PureWindowsPath("C:/Users/someone")
    for written in (str(home / "x.tsv"), (home / "x.tsv").as_posix()):
        assert _holds_home(json.dumps({"a": [{"b": f"reading {written}"}]}), home)
    assert not _holds_home(json.dumps({"a": "x.tsv"}), home)


def test_run_id_and_hash_sections(tmp_path):
    c = load_config(write_cfg(tmp_path))
    assert re.fullmatch(r"\d{8}T\d{6}Z_[0-9a-f]{8}", make_run_id(datetime(2027, 1, 1, tzinfo=UTC), config_hash(c), "ab" * 32))
    c2 = load_config(write_cfg(tmp_path, cards={"max_cards": 10}))
    assert config_hash(c, ["input", "loci"]) == config_hash(c2, ["input", "loci"]) and config_hash(c) != config_hash(c2)


def test_stage_freshness(tmp_path):
    out = tmp_path / "a.parquet"; out.write_bytes(b"x")  # noqa: E702
    rec = make_record(stage="m0", status="ok", input_hashes={"s": "1"}, config_hash="c", outputs={"a.parquet": "h"})
    write_stage_record(tmp_path, rec)
    assert stage_is_fresh(tmp_path, "m0", {"s": "1"}, "c")
    assert not stage_is_fresh(tmp_path, "m0", {"s": "2"}, "c") and not stage_is_fresh(tmp_path, "m0", {"s": "1"}, "d")
    write_stage_record(tmp_path, dataclasses.replace(rec, status="failed"))
    assert not stage_is_fresh(tmp_path, "m0", {"s": "1"}, "c")


def test_redact_and_manifest_privacy(tmp_path, monkeypatch):
    assert redact("key=FAKE-KEY-9d1c end", ["FAKE-KEY-9d1c"]) == "key=[REDACTED] end"
    monkeypatch.setenv("ALPHAGENOME_API_KEY", "FAKE-KEY-9d1c")
    cfg = load_config(write_cfg(tmp_path, input={"ancestry": f"see {Path.home() / 'notes'}"}))
    text = json.dumps(build_manifest(tmp_path, cfg, {}))
    assert "FAKE-KEY-9d1c" not in text and not _holds_home(text) and getpass.getuser() not in text


def test_redact_ignores_empty_secrets_and_removes_the_longest_first() -> None:
    assert redact("abc", [""]) == "abc"
    assert redact("abcd", ["ab", "abcd"]) == "[REDACTED]"


def test_sha256_file(tmp_path: Path) -> None:
    path = tmp_path / "f"
    path.write_bytes(b"abc")
    assert sha256_file(path) == hashlib.sha256(b"abc").hexdigest()


def test_run_id_depends_on_both_hashes_and_is_written_in_utc() -> None:
    started = datetime.fromisoformat("2027-01-01T09:30:05+09:00")
    base = make_run_id(started, "a" * 64, "b" * 64)
    assert base.startswith("20270101T003005Z_")
    assert base != make_run_id(started, "c" * 64, "b" * 64)
    assert base != make_run_id(started, "a" * 64, "c" * 64)


def test_stage_is_not_fresh_without_a_record_or_an_output(tmp_path: Path) -> None:
    assert not stage_is_fresh(tmp_path, "m0", {}, "c")
    record = make_record(
        stage="m0", status="ok", input_hashes={}, config_hash="c", outputs={"a.parquet": "h"}
    )
    write_stage_record(tmp_path, record)
    assert not stage_is_fresh(tmp_path, "m0", {}, "c")
    (tmp_path / "stages" / "m0.json").write_text("{", encoding="utf-8")
    assert not stage_is_fresh(tmp_path, "m0", {}, "c")


def test_stage_record_warnings_hold_no_secret(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ALPHAGENOME_API_KEY", "FAKE-KEY-9d1c")
    record = make_record(
        stage="m0",
        status="failed",
        input_hashes={},
        config_hash="c",
        outputs={},
        warnings=[f"rejected FAKE-KEY-9d1c while reading {Path.home() / 'x.tsv'}"],
    )
    write_stage_record(tmp_path, record)
    text = (tmp_path / "stages" / "m0.json").read_text(encoding="utf-8")
    assert "FAKE-KEY-9d1c" not in text and not _holds_home(text)


def test_manifest_holds_the_provenance_items(tmp_path: Path) -> None:
    (tmp_path / "sumstats.tsv").write_bytes(b"abc")
    cfg = load_config(write_cfg(tmp_path))
    run_dir = tmp_path / "runs" / "r1"
    (run_dir / "a.parquet").parent.mkdir(parents=True)
    record = make_record(
        stage="m0",
        status="ok",
        input_hashes={},
        config_hash="c",
        outputs={"a.parquet": "h"},
        rows={"a.parquet": 3},
        warnings=["w"],
    )
    write_stage_record(run_dir, record)
    manifest = build_manifest(
        run_dir, cfg, {"n_loci": 2, "bundle_version": "2.0.0", "backend": {"lookups": 7}}
    )
    assert manifest["input"] == {
        "path": "../sumstats.tsv",
        "sha256": hashlib.sha256(b"abc").hexdigest(),
        "bytes": 3,
    }
    assert manifest["config"]["runtime"]["out_dir"] == "."
    assert manifest["config"]["reference"]["bundle"] == "../bundle"
    assert manifest["run_dir"] == "r1" and manifest["seed"] == 20270101 and manifest["n_loci"] == 2
    assert manifest["bundle_version"] == "2.0.0" and manifest["bundle_doi"] is None
    assert manifest["theta_frozen_version"] is None
    assert manifest["backend"] == {
        "name": "atlas",
        "model_version": None,
        "scorer_hash": None,
        "lookups": 7,
        "cache_hits": 0,
        "failures": 0,
    }
    assert manifest["stages"]["m0"]["rows"] == {"a.parquet": 3}
    assert manifest["stages"]["m0"]["warnings"] == ["w"]
    assert manifest["epispectra_version"] == "2.0.0"
    assert manifest["python_version"].startswith(f"{sys.version_info.major}.")
    assert manifest["os"] and manifest["packages"]["numpy"] and "git_commit" in manifest
    json.dumps(manifest)


def test_manifest_of_a_missing_input_has_no_hash(tmp_path: Path) -> None:
    manifest = build_manifest(tmp_path, load_config(write_cfg(tmp_path)), {})
    assert manifest["input"]["sha256"] is None and manifest["input"]["bytes"] is None


def test_manifest_hides_the_user_for_paths_outside_out_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home" / "zelda"
    monkeypatch.setattr(Path, "home", lambda: home)
    monkeypatch.setattr(getpass, "getuser", lambda: "zelda")
    cfg = load_config(
        write_cfg(
            tmp_path,
            input={"sumstats": str(home / "gwas" / "zelda_trait.tsv")},
            runtime={"out_dir": str(tmp_path / "elsewhere" / "runs")},
        )
    )
    manifest = build_manifest(tmp_path / "elsewhere" / "runs" / "r1", cfg, {"note": str(home)})
    text = json.dumps(manifest)
    assert "zelda" not in text
    assert manifest["input"]["path"].endswith("[REDACTED]_trait.tsv")


def test_log_formatter_redacts_messages_and_tracebacks() -> None:
    formatter = RedactingFormatter("%(message)s", secrets=("FAKE-KEY-9d1c",))
    try:
        raise ValueError(f"bad key FAKE-KEY-9d1c at {Path.home() / 'x'}")
    except ValueError:
        record = logging.LogRecord(
            "t", logging.ERROR, __file__, 1, "key %s", ("FAKE-KEY-9d1c",), sys.exc_info()
        )
    text = formatter.format(record)
    assert text.startswith("key [REDACTED]") and "ValueError" in text
    assert "FAKE-KEY-9d1c" not in text and f"{Path.home()}/x" not in text


def test_peak_rss_mb() -> None:
    peak = peak_rss_mb()
    assert math.isfinite(peak) and peak >= 0
    if sys.platform in ("linux", "win32"):
        assert peak > 0


def test_make_stage_record(tmp_path: Path) -> None:
    (tmp_path / "a.parquet").write_bytes(b"abc")
    (tmp_path / "b.json").write_bytes(b"{}")
    started = datetime.now(UTC)
    rec = make_stage_record(
        "m0",
        tmp_path,
        input_hashes={"s": "1"},
        config_hash="c",
        outputs=["a.parquet", "b.json"],
        rows={"a.parquet": 3},
        warnings=["w"],
        started=started,
    )
    assert rec.outputs == {name: sha256_file(tmp_path / name) for name in ("a.parquet", "b.json")}
    assert (rec.stage, rec.status, rec.rows, rec.warnings) == ("m0", "ok", {"a.parquet": 3}, ["w"])
    assert rec.seconds >= 0 and rec.max_rss_mb >= 0
    assert datetime.fromisoformat(rec.started) == started <= datetime.fromisoformat(rec.finished)
    write_stage_record(tmp_path, rec)
    assert stage_is_fresh(tmp_path, "m0", {"s": "1"}, "c")


@pytest.mark.parametrize("error", [OSError, KeyError, ImportError])
def test_scrub_works_without_a_user_name(monkeypatch: pytest.MonkeyPatch, error: type[Exception]) -> None:
    def no_user() -> str:
        raise error("no user")

    monkeypatch.setattr(getpass, "getuser", no_user)
    assert scrub(f"read {Path.home() / 'x.tsv'}").startswith("read [REDACTED]")
