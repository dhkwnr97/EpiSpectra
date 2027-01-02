"""``scripts/v2/reference_run_report.py`` on finished and unfinished synthetic runs."""

import importlib.util
import json
import re
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

import polars as pl
import pytest

from epispectra import __version__
from epispectra.config import Config, config_hash, load_config
from epispectra.m2.fake import FakeBackend
from epispectra.pipeline import STAGE_FUNCS, STAGES, run_pipeline
from epispectra.provenance import sha256_file
from tests.fixtures.runs import latest_run_dir, raising_stage

_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "v2" / "reference_run_report.py"


Main = Callable[[list[str]], int]


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("reference_run_report", _SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def main() -> Main:
    return _load().main


def _report(main: Main, run_dir: Path, tmp_path: Path) -> str:
    out = tmp_path / "reference_run.md"
    assert main([str(run_dir), "--out", str(out)]) == 0
    return out.read_text(encoding="utf-8")


def _value(text: str, name: str) -> str:
    found = re.search(rf"^\| {re.escape(name)} \| (.*?) \|$", text, re.M)
    assert found, name
    return found[1]


def _verdict(text: str, name: str) -> str:
    found = re.search(rf"^- {name}: (pass|fail|not evaluable)\b", text, re.M)
    assert found, name
    return found[1]


def _edit(run_dir: Path, change: Callable[[dict[str, Any]], None]) -> None:
    path = run_dir / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    change(manifest)
    path.write_text(json.dumps(manifest), encoding="utf-8")


@pytest.fixture
def run_dir(fake_cfg: Config, with_fake: FakeBackend) -> Path:
    return run_pipeline(fake_cfg)


def test_report_of_a_finished_run(main: Main, run_dir: Path, tmp_path: Path) -> None:
    text = _report(main, run_dir, tmp_path)
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    stages = manifest["stages"]
    for name in STAGES:
        assert re.search(rf"^\| {name} \| ok \| [0-9.]+ \| [0-9]+ \|$", text, re.M), name
    total = sum(stage["seconds"] for stage in stages.values())
    assert f"{total:.1f} s" in _value(text, "Total time")
    assert _value(text, "Tool version") == __version__
    assert _value(text, "Bundle version") == manifest["bundle_version"]
    assert _value(text, "Config hash") == config_hash(load_config(run_dir / "config.resolved.yaml"))
    assert _value(text, "Loci") == "5"
    assert _value(text, "Candidates") == str(stages["m5"]["rows"]["m5_posterior.parquet"])
    assert _value(text, "Lookups") == str(manifest["backend"]["lookups"])
    assert _value(text, "Cache hits") == "0" and _value(text, "Failed lookups") == "0"
    assert _value(text, "Cards") == str(stages["m6"]["counts"]["cards"])
    assert float(_value(text, "Largest ledger residual")) <= 1e-9
    assert _verdict(text, "A2") == "pass" and _verdict(text, "A3") == "pass"
    # No run records whether a GPU was used, so nothing passes by default.
    assert _verdict(text, "A10") == "not evaluable" and "GPU use is not recorded" in text


def _with_gpu_none(main: Main, run_dir: Path, tmp_path: Path) -> str:
    out = tmp_path / "gpu.md"
    assert main([str(run_dir), "--out", str(out), "--gpu", "none"]) == 0
    return out.read_text(encoding="utf-8")


def test_the_person_can_state_the_gpu(main: Main, run_dir: Path, tmp_path: Path) -> None:
    out = tmp_path / "r.md"
    assert main([str(run_dir), "--out", str(out), "--gpu", "none"]) == 0
    text = out.read_text(encoding="utf-8")
    assert _verdict(text, "A10") == "pass" and "stated by the person" in text
    assert main([str(run_dir), "--out", str(out), "--gpu", "used"]) == 0
    assert _verdict(out.read_text(encoding="utf-8"), "A10") == "fail"


def test_limits_that_are_exceeded_fail(main: Main, run_dir: Path, tmp_path: Path) -> None:
    def change(manifest: dict[str, Any]) -> None:
        manifest["stages"]["m5"]["seconds"] = 90_000.0
        manifest["stages"]["m6"]["max_rss_mb"] = 30_000.0

    _edit(run_dir, change)
    text = _report(main, run_dir, tmp_path)
    assert _verdict(text, "A3") == "fail" and _verdict(text, "A10") == "fail"


def test_a_ledger_that_does_not_add_up_fails(main: Main, run_dir: Path, tmp_path: Path) -> None:
    path = run_dir / "m5_posterior.parquet"
    table = pl.read_parquet(path).with_columns(log_alpha=pl.col("log_alpha") + 1e-6)
    table.write_parquet(path)
    _edit(run_dir, lambda m: m["stages"]["m5"]["outputs"].update({path.name: sha256_file(path)}))
    assert _verdict(_report(main, run_dir, tmp_path), "A2") == "fail"


def test_a_table_that_is_not_the_one_of_the_record_is_not_judged(
    main: Main, run_dir: Path, tmp_path: Path
) -> None:
    path = run_dir / "m5_posterior.parquet"
    table = pl.read_parquet(path).head(1)
    table.write_parquet(path)
    text = _report(main, run_dir, tmp_path)
    assert _value(text, "Largest ledger residual") == "not recorded"
    assert _verdict(text, "A2") == "not evaluable"


def test_what_the_run_did_not_record_is_not_evaluable(
    main: Main, run_dir: Path, tmp_path: Path
) -> None:
    def change(manifest: dict[str, Any]) -> None:
        manifest["stages"]["m0"]["max_rss_mb"] = 0.0  # a platform without the measurement
        del manifest["stages"]["m6"]["counts"]["cards"]
        manifest["bundle_version"] = None

    _edit(run_dir, change)
    (run_dir / "logs" / "run.log").unlink()
    text = _report(main, run_dir, tmp_path)
    assert _value(text, "Peak memory") == "not recorded"
    assert _value(text, "Cards") == "not recorded"
    assert _value(text, "Bundle version") == "not recorded"
    assert _verdict(text, "A3") == "not evaluable" and _verdict(text, "A10") == "not evaluable"


def test_without_a_log_neither_time_nor_memory_passes(
    main: Main, run_dir: Path, tmp_path: Path
) -> None:
    (run_dir / "logs" / "run.log").unlink()
    text = _with_gpu_none(main, run_dir, tmp_path)
    assert _verdict(text, "A3") == "not evaluable" and _verdict(text, "A10") == "not evaluable"
    assert "memory of earlier attempts is not recorded" in text


@pytest.mark.parametrize("left", ["nothing", "one line less"])
def test_an_incomplete_log_lets_neither_time_nor_memory_pass(
    main: Main, run_dir: Path, tmp_path: Path, left: str
) -> None:
    path = run_dir / "logs" / "run.log"
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    kept = [line for line in lines if not line.endswith(" m3: started\n")]
    assert len(kept) == len(lines) - 1
    path.write_text("" if left == "nothing" else "".join(kept), encoding="utf-8")
    text = _with_gpu_none(main, run_dir, tmp_path)
    assert _verdict(text, "A3") == "not evaluable" and _verdict(text, "A10") == "not evaluable"
    assert "Without a start in the log:" in text and "m3" in text
    assert "the log lacks the start of a stage" in text
    # What is over a limit fails all the same.
    _edit(run_dir, lambda m: m["stages"]["m6"].update(seconds=90_000.0, max_rss_mb=30_000.0))
    text = _with_gpu_none(main, run_dir, tmp_path)
    assert _verdict(text, "A3") == "fail" and _verdict(text, "A10") == "fail"


def test_an_unfinished_run_is_said_to_be_one(
    main: Main,
    fake_cfg: Config,
    with_fake: FakeBackend,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    with monkeypatch.context() as patch:
        patch.setitem(STAGE_FUNCS, "m5", raising_stage)
        with pytest.raises(RuntimeError):
            run_pipeline(fake_cfg)
    run_dir = latest_run_dir(fake_cfg)
    text = _report(main, run_dir, tmp_path)
    assert "The run did not finish" in text
    for name in ("A2", "A3", "A10"):
        assert _verdict(text, name) == "not evaluable"

    run_pipeline(fake_cfg, resume=True)
    text = _report(main, run_dir, tmp_path)
    assert "The run did not finish" not in text and "resumed" in text
    assert "sum of the recorded stage times" in text
    # m5 was started twice: the time of the first attempt is in no record.
    assert "m5" in text and _verdict(text, "A3") == "not evaluable"
    assert _verdict(text, "A2") == "pass"
    # Nor is the memory of the first attempt, which may be the one that ran out.
    text = _with_gpu_none(main, run_dir, tmp_path)
    assert _verdict(text, "A10") == "not evaluable"
    assert "memory of earlier attempts is not recorded" in text
    # A recorded peak above the limit fails whatever else holds.
    _edit(run_dir, lambda m: m["stages"]["m6"].update(max_rss_mb=30_000.0))
    assert _verdict(_with_gpu_none(main, run_dir, tmp_path), "A10") == "fail"


def test_a_resume_that_repeats_no_stage_keeps_the_verdict(
    main: Main, fake_cfg: Config, with_fake: FakeBackend, tmp_path: Path
) -> None:
    run_dir = run_pipeline(fake_cfg, ["m0", "m1_bf"])
    assert (
        run_pipeline(
            fake_cfg,
            ["m3", "m4", "m1_pass1", "m2_lookup", "m5", "m2_motifs", "m2_live", "m6"],
            resume=True,
        )
        == run_dir
    )
    text = _report(main, run_dir, tmp_path)
    assert "resumed" in text and _verdict(text, "A3") == "pass"


def test_a_run_from_the_cache_is_no_measure_of_the_time(
    main: Main, fake_cfg: Config, with_fake: FakeBackend, run_dir: Path, tmp_path: Path
) -> None:
    second = run_pipeline(fake_cfg)
    manifest = json.loads((second / "manifest.json").read_text(encoding="utf-8"))
    hits = manifest["backend"]["cache_hits"]
    assert hits > 0
    text = _report(main, second, tmp_path)
    assert _verdict(text, "A3") == "not evaluable"
    (line,) = [line for line in text.splitlines() if line.startswith("- A3:")]
    assert f"{hits} results came from the cache" in line and "empty cache" in line


def test_unrecorded_cache_hits_do_not_pass_the_time(
    main: Main, run_dir: Path, tmp_path: Path
) -> None:
    _edit(run_dir, lambda m: m["backend"].pop("cache_hits"))
    assert _verdict(_report(main, run_dir, tmp_path), "A3") == "not evaluable"


def _set_total(run_dir: Path, seconds: float) -> None:
    def change(manifest: dict[str, Any]) -> None:
        for record in manifest["stages"].values():
            record["seconds"] = 0.0
        manifest["stages"]["m0"]["seconds"] = seconds

    _edit(run_dir, change)


def _a3_line(text: str) -> str:
    (line,) = [line for line in text.splitlines() if line.startswith("- A3:")]
    return line


def test_exactly_24_hours_of_a_cold_run_pass(main: Main, run_dir: Path, tmp_path: Path) -> None:
    _set_total(run_dir, 86_400.0)
    text = _report(main, run_dir, tmp_path)
    assert _verdict(text, "A3") == "pass" and "lower bound" not in _a3_line(text)


def test_over_24_hours_with_cache_hits_fails(main: Main, run_dir: Path, tmp_path: Path) -> None:
    _edit(run_dir, lambda m: m["backend"].update(cache_hits=7))
    _set_total(run_dir, 86_401.0)
    text = _report(main, run_dir, tmp_path)
    assert _verdict(text, "A3") == "fail"
    assert "lower bound" in _a3_line(text) and "7 results came from the cache" in _a3_line(text)


def test_over_24_hours_with_repeated_starts_fails(
    main: Main, run_dir: Path, tmp_path: Path
) -> None:
    with (run_dir / "logs" / "run.log").open("a", encoding="utf-8") as log:
        log.write("2027-01-02 00:00:00,000 UTC INFO m5: started\n")
    _set_total(run_dir, 86_401.0)
    text = _report(main, run_dir, tmp_path)
    assert _verdict(text, "A3") == "fail"
    assert "lower bound" in _a3_line(text) and "started more than once" in _a3_line(text)


def test_a_directory_that_is_no_run_is_refused(main: Main, tmp_path: Path) -> None:
    out = tmp_path / "r.md"
    assert main([str(tmp_path), "--out", str(out)]) == 2 and not out.exists()
