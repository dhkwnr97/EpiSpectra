# The test bodies from the task brief are kept verbatim and leave parameters unannotated.
# pyright: reportMissingParameterType=false, reportUnknownParameterType=false
# pyright: reportUnknownArgumentType=false, reportUnknownVariableType=false
"""``doctor``, and the Atlas backend in the pipeline; the service is a stub."""

import json
import logging
import sqlite3
from collections.abc import Callable, Iterator, Sequence
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from typing import Any

import polars as pl
import pytest
from alphagenome.atlas import atlas
from click.testing import Result

from epispectra.config import Config
from epispectra.m0.refseq import RefGenome
from epispectra.m2 import lookup
from epispectra.m2.atlas import AtlasBackend
from epispectra.m2.backend import SCORER_OUTPUT_TYPE, VariantScores
from epispectra.m2.fake import FakeBackend
from epispectra.m2.lookup import LookupFailed, make_backend
from epispectra.pipeline import RunContext, UsageError, dry_run_report, run_pipeline
from tests.fixtures.runs import latest_run_dir, with_patch, write_yaml
from tests.m2.stub_atlas import StubAtlasClient

Cli = Callable[[Sequence[str]], Result]
KEY = "FAKE-KEY-9d1c"


def test_doctor_reports_without_printing_key(cli, offline_cfg_path, monkeypatch):
    monkeypatch.setenv("ALPHAGENOME_API_KEY", "FAKE-KEY-9d1c")
    res = cli(["doctor", str(offline_cfg_path), "--no-network"])
    assert res.exit_code == 0 and "FAKE-KEY-9d1c" not in res.stdout and "API key: set" in res.stdout


def _atlas_cfg(cfg: Config) -> Config:
    """A config whose ``ag_impact`` does not need the AVI score."""
    return with_patch(cfg, sequence={"backend": "atlas"}, prior={"ag_source": "context_max"})


@pytest.fixture
def stub(monkeypatch: pytest.MonkeyPatch) -> StubAtlasClient:
    """The client that ``atlas.create`` gives, with a made-up key in the environment."""
    client = StubAtlasClient()  # the scorers and columns of the service
    def create(api_key: str, timeout: float | None = None) -> StubAtlasClient:
        return client

    monkeypatch.setattr(atlas, "create", create)
    monkeypatch.setenv("ALPHAGENOME_API_KEY", KEY)
    return client


def _doctor(cli: Cli, cfg: Config, tmp_path: Path, *options: str) -> Result:
    res = cli(["doctor", str(write_yaml(tmp_path, cfg)), *options])
    assert KEY not in res.output
    return res


def _no_client(monkeypatch: pytest.MonkeyPatch) -> None:
    def create(api_key: str, timeout: float | None = None) -> None:
        raise AssertionError("a connection was opened")

    monkeypatch.setattr(atlas, "create", create)


def test_doctor_measures_and_keeps_the_rate(
    cli: Cli, offline_cfg: Config, tmp_path: Path, stub: StubAtlasClient
) -> None:
    cfg = _atlas_cfg(offline_cfg)
    res = _doctor(cli, cfg, tmp_path)
    assert res.exit_code == 0, res.output
    kept = json.loads((cfg.runtime.cache_dir / "throughput.json").read_text(encoding="utf-8"))
    rate = kept["variants_per_second"]
    assert rate > 0 and kept["variants"] == 20
    assert f"{rate:.2f} variants/s" in res.stdout
    for lookups in (30_000, 60_000):
        assert f"{lookups:,} lookups: {lookups / rate / 3600:.1f} h" in res.stdout
    (line,) = [x for x in res.stdout.splitlines() if x.startswith("Estimated time")]
    assert "rough estimate" in line and "20 lookups" in line and "retries" in line
    # Twenty different SNVs whose REF is that of the reference.
    genome = RefGenome(cfg.reference.genome)
    assert len(set(stub.calls)) == 20
    for variant_id in stub.calls:
        chrom, pos, ref, alt = variant_id.split(":")
        assert genome.fetch(chrom, int(pos) - 1, int(pos)) == ref and alt in "ACGT" and alt != ref


def test_doctor_without_network_builds_no_client(
    cli: Cli, offline_cfg: Config, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _no_client(monkeypatch)
    monkeypatch.setenv("ALPHAGENOME_API_KEY", KEY)
    res = _doctor(cli, _atlas_cfg(offline_cfg), tmp_path, "--no-network")
    assert res.exit_code == 0, res.output
    assert not offline_cfg.runtime.cache_dir.exists()


def test_doctor_needs_the_key_for_a_backend_only(
    cli: Cli, offline_cfg: Config, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _no_client(monkeypatch)
    res = _doctor(cli, _atlas_cfg(offline_cfg), tmp_path)
    assert res.exit_code == 1 and "API key: FAIL not set" in res.stdout
    res = _doctor(cli, offline_cfg, tmp_path)
    assert res.exit_code == 0 and "API key: not set" in res.stdout


def _default_atlas_cfg(cfg: Config) -> Config:
    """The template's ``prior.ag_source``, which is ``avi``, with the Atlas."""
    return with_patch(cfg, sequence={"backend": "atlas"})


def test_doctor_passes_the_avi_source(
    cli: Cli, offline_cfg: Config, tmp_path: Path, stub: StubAtlasClient
) -> None:
    cfg = _default_atlas_cfg(offline_cfg)
    assert cfg.prior.ag_source == "avi"
    for options in ([], ["--no-network"]):
        res = _doctor(cli, cfg, tmp_path, *options)
        assert res.exit_code == 0 and "context_max" not in res.stdout, res.output


def test_doctor_says_how_many_trial_lookups_carried_the_score(
    cli: Cli, offline_cfg: Config, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class HalfWithoutAvi(FakeBackend):
        def score_variants(self, variant_ids: Sequence[str]) -> Iterator[VariantScores]:
            for i, scores in enumerate(super().score_variants(variant_ids)):
                yield replace(scores, avi=float("nan") if i % 4 else None) if i % 2 else scores

    monkeypatch.setenv("ALPHAGENOME_API_KEY", KEY)
    monkeypatch.setattr(AtlasBackend, "from_env", lambda max_workers: HalfWithoutAvi())  # pyright: ignore[reportUnknownLambdaType]
    res = _doctor(cli, _default_atlas_cfg(offline_cfg), tmp_path)
    assert res.exit_code == 0, res.output  # a statement, not a check that fails
    assert "Score of prior.ag_source avi: AVI score carried by 10 of the 20 found" in res.stdout
    res = _doctor(cli, _atlas_cfg(offline_cfg), tmp_path)
    assert "context_max: track quantile carried by 20 of the 20 found" in res.stdout


def test_doctor_says_when_the_service_has_no_avi_score(
    cli: Cli, offline_cfg: Config, tmp_path: Path, stub: StubAtlasClient
) -> None:
    del stub.metadata["AVI_SCORE"]
    res = _doctor(cli, _default_atlas_cfg(offline_cfg), tmp_path)
    assert res.exit_code == 1 and "prior.ag_source: FAIL" in res.stdout
    assert "AVI_SCORE" in res.stdout and "context_max" in res.stdout
    res = _doctor(cli, _atlas_cfg(offline_cfg), tmp_path)
    assert res.exit_code == 0, res.output


def test_a_run_with_the_default_ag_source(offline_cfg: Config, stub: StubAtlasClient) -> None:
    rd = run_pipeline(_default_atlas_cfg(offline_cfg))
    variant = pl.read_parquet(rd / "m2_variant.parquet")
    assert variant["ag_source"].unique().to_list() == ["avi"]
    assert variant["avi"].null_count() == 0 and not variant["backend_missing"].any()
    tracks = pl.read_parquet(rd / "m2_tracks.parquet")
    assert tracks.height > 0 and set(tracks["scorer"]) <= set(SCORER_OUTPUT_TYPE)


def test_a_service_that_refuses_every_substitution_fails_the_run(
    offline_cfg: Config, stub: StubAtlasClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(variant: object, *, requested_scorers: Sequence[str]) -> None:
        raise ValueError("invalid request")

    monkeypatch.setattr(stub, "query_variant", refuse)
    monkeypatch.setattr(lookup.time, "sleep", lambda s: None)  # pyright: ignore[reportUnknownLambdaType]
    cfg = _default_atlas_cfg(offline_cfg)
    with pytest.raises(LookupFailed):
        run_pipeline(cfg)
    rd = latest_run_dir(cfg)
    assert not (rd / "m2_variant.parquet").exists()
    with closing(sqlite3.connect(cfg.runtime.cache_dir / "lookups.sqlite")) as db:
        assert db.execute("SELECT COUNT(*) FROM lookups").fetchone() == (0,)


def test_doctor_checks_the_key_for_the_live_backend_and_sends_nothing(
    cli: Cli, offline_cfg: Config, tmp_path: Path, stub: StubAtlasClient
) -> None:
    cfg = with_patch(offline_cfg, sequence={"backend": "live"})
    res = _doctor(cli, cfg, tmp_path)
    assert res.exit_code == 0 and "Backend: live" in res.stdout, res.output
    assert "Trial lookups: not run" in res.stdout and stub.calls == []


def test_doctor_fails_for_the_live_backend_without_a_key(
    cli: Cli, offline_cfg: Config, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("ALPHAGENOME_API_KEY", raising=False)
    res = _doctor(cli, with_patch(offline_cfg, sequence={"backend": "live"}), tmp_path)
    assert res.exit_code == 1 and "API key: FAIL" in res.stdout


@pytest.mark.parametrize("name", ["genome", "bundle", "chain"])
def test_doctor_reports_a_missing_file(
    cli: Cli, offline_cfg: Config, tmp_path: Path, name: str
) -> None:
    cfg = with_patch(offline_cfg, reference={name: tmp_path / "absent"})
    if name == "chain":
        cfg = with_patch(cfg, input={"build": "hg19"})
    res = _doctor(cli, cfg, tmp_path, "--no-network")
    assert res.exit_code == 1 and "FAIL" in res.stdout


def test_doctor_needs_no_chain_file_for_hg38(
    cli: Cli, offline_cfg: Config, tmp_path: Path
) -> None:
    cfg = with_patch(offline_cfg, reference={"chain": tmp_path / "absent"})
    res = _doctor(cli, cfg, tmp_path, "--no-network")
    assert res.exit_code == 0 and "Chain file: not needed" in res.stdout, res.output


def test_doctor_reports_a_config_that_cannot_be_read(cli: Cli, tmp_path: Path) -> None:
    res = cli(["doctor", str(tmp_path / "absent.yaml"), "--no-network"])
    assert res.exit_code == 1 and "Config: FAIL" in res.stdout and "Python:" in res.stdout


def test_doctor_without_config(
    cli: Cli, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stub: StubAtlasClient
) -> None:
    monkeypatch.chdir(tmp_path)  # holds no reference/hg38.fa
    res = cli(["doctor"])
    assert res.exit_code == 0, res.output
    assert "API key: set" in res.stdout and "Trial lookups: not run" in res.stdout
    assert stub.calls == []


def test_doctor_says_whether_the_transform_is_there(
    cli: Cli, offline_cfg: Config, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ALPHAGENOME_API_KEY", KEY)
    res = _doctor(cli, offline_cfg, tmp_path, "--no-network")
    assert "ag_transform.json: ok" in res.stdout
    _remove_transform(offline_cfg)
    res = _doctor(cli, offline_cfg, tmp_path, "--no-network")
    assert res.exit_code == 0 and "ag_transform.json: not usable" in res.stdout
    res = _doctor(cli, _atlas_cfg(offline_cfg), tmp_path, "--no-network")
    assert res.exit_code == 1 and "ag_transform.json: FAIL" in res.stdout


def test_doctor_fails_when_the_trial_lookups_fail(
    cli: Cli, offline_cfg: Config, tmp_path: Path, stub: StubAtlasClient
) -> None:
    stub.metadata_raises = PermissionError(f"refused {KEY}")
    res = _doctor(cli, _atlas_cfg(offline_cfg), tmp_path)
    assert res.exit_code == 1 and "Trial lookups: FAIL" in res.stdout
    assert "refused the credentials" in res.stdout
    assert not (offline_cfg.runtime.cache_dir / "throughput.json").exists()


def test_doctor_prints_no_text_of_an_unexpected_error(
    cli: Cli,
    offline_cfg: Config,
    tmp_path: Path,
    stub: StubAtlasClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def broken(self: AtlasBackend) -> None:
        raise KeyError(f"text with {KEY}")

    monkeypatch.setattr(AtlasBackend, "track_table", broken)
    res = _doctor(cli, _atlas_cfg(offline_cfg), tmp_path)
    assert res.exit_code == 1 and "KeyError" in res.stdout and "text with" not in res.output


# --- the dry run and the stored rate ----------------------------------------------


def _dry_report(cfg: Config) -> dict[str, Any]:
    rd = run_pipeline(cfg, dry_run=True)
    return dry_run_report(RunContext(cfg, rd, logging.getLogger("test")))


def _store(cfg: Config, text: str) -> None:
    cfg.runtime.cache_dir.mkdir(parents=True, exist_ok=True)
    (cfg.runtime.cache_dir / "throughput.json").write_bytes(text.encode())


def test_dry_run_takes_the_measured_rate(offline_cfg: Config) -> None:
    cfg = _atlas_cfg(offline_cfg)
    _store(cfg, '{"variants_per_second": 2.5}')
    report = _dry_report(cfg)
    hours = report["expected_lookups"] / 2.5 / 3600
    assert report["expected_lookups"] > 0
    assert (report["hours_low"], report["hours_high"]) == (hours, hours)


@pytest.mark.parametrize(
    "text",
    ["", "[]", "{}", '{"variants_per_second": 0}', '{"variants_per_second": -1}',
     '{"variants_per_second": "2"}', '{"variants_per_second": NaN}',
     '{"variants_per_second": true}'],
)
def test_dry_run_ignores_a_file_without_a_rate(offline_cfg: Config, text: str) -> None:
    cfg = _atlas_cfg(offline_cfg)
    _store(cfg, text)
    report = _dry_report(cfg)
    assert report["hours_low"] == report["expected_lookups"] / 20 / 3600
    assert report["hours_high"] == report["expected_lookups"] / 1.5 / 3600


# --- the backend in the pipeline ---------------------------------------------------


def _remove_transform(cfg: Config) -> None:
    """A bundle without ``ag_transform.json``, which its manifest does not name either."""
    (cfg.reference.bundle / "ag_transform.json").unlink()
    path = cfg.reference.bundle / "bundle_manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["files"].pop("ag_transform.json", None)
    path.write_bytes(json.dumps(manifest).encode())


def test_building_the_backend_opens_no_connection(
    offline_cfg: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    _no_client(monkeypatch)
    monkeypatch.setenv("ALPHAGENOME_API_KEY", KEY)
    backend = make_backend(_atlas_cfg(offline_cfg))
    assert isinstance(backend, AtlasBackend) and backend.name == "atlas"


def test_a_run_through_the_adapter(offline_cfg: Config, stub: StubAtlasClient) -> None:
    cfg = _atlas_cfg(offline_cfg)
    rd = run_pipeline(cfg)
    block = json.loads((rd / "manifest.json").read_text(encoding="utf-8"))["backend"]
    assert block["name"] == "atlas" and block["model_version"].startswith("atlas-")
    assert block["lookups"] == len(stub.calls) > 0 and block["failures"] == 0


def test_a_fresh_run_without_a_key_ends_before_any_stage(
    cli: Cli, offline_cfg: Config, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _no_client(monkeypatch)
    cfg = _atlas_cfg(offline_cfg)
    res = cli(["run", str(write_yaml(tmp_path, cfg))])
    assert res.exit_code == 2 and "ALPHAGENOME_API_KEY" in res.stderr, res.output
    assert not cfg.runtime.out_dir.exists()


def test_a_finished_run_resumes_without_a_key(
    offline_cfg: Config, stub: StubAtlasClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _atlas_cfg(offline_cfg)
    rd = run_pipeline(cfg)
    monkeypatch.delenv("ALPHAGENOME_API_KEY")
    _no_client(monkeypatch)
    assert run_pipeline(cfg, resume=True) == rd


@pytest.mark.parametrize("record", [None, '{"status": "failed"}', "not json"])
def test_an_unfinished_run_needs_the_key_to_resume(
    offline_cfg: Config,
    stub: StubAtlasClient,
    monkeypatch: pytest.MonkeyPatch,
    record: str | None,
) -> None:
    cfg = _atlas_cfg(offline_cfg)
    run_pipeline(cfg)
    rd = latest_run_dir(cfg)
    path = rd / "stages" / "m2_lookup.json"
    if record is None:
        path.unlink()
    else:
        path.write_bytes(record.encode())
    (rd / "manifest.json").unlink()
    monkeypatch.delenv("ALPHAGENOME_API_KEY")
    with pytest.raises(UsageError, match="ALPHAGENOME_API_KEY"):
        run_pipeline(cfg, resume=True)
    assert not (rd / "manifest.json").exists()


@pytest.mark.parametrize("content", [None, b'{"schema": 1}', b"not json"])
def test_a_backend_needs_the_transform_of_the_bundle(
    cli: Cli, offline_cfg: Config, tmp_path: Path, stub: StubAtlasClient, content: bytes | None
) -> None:
    _remove_transform(offline_cfg)
    if content is not None:
        (offline_cfg.reference.bundle / "ag_transform.json").write_bytes(content)
    cfg = _atlas_cfg(offline_cfg)
    for options in ([], ["--dry-run"]):
        res = cli(["run", str(write_yaml(tmp_path, cfg)), *options])
        assert res.exit_code == 2 and "ag_transform.json" in res.stderr, res.output
        assert not cfg.runtime.out_dir.exists()
    assert stub.metadata_calls == 0
    res = cli(["run", str(write_yaml(tmp_path, offline_cfg))])
    assert res.exit_code == 0, res.output


def test_doctor_fails_on_a_service_that_answers_without_scores(
    cli: Cli, offline_cfg: Config, tmp_path: Path, stub: StubAtlasClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    def nothing(variant: object, *, requested_scorers: Sequence[str]) -> dict[str, object]:
        return {}

    monkeypatch.setattr(stub, "query_variant", nothing)
    cfg = _atlas_cfg(offline_cfg)
    res = _doctor(cli, cfg, tmp_path)
    assert res.exit_code == 1 and "Trial lookups: FAIL" in res.stdout
    assert not (cfg.runtime.cache_dir / "throughput.json").exists()


def test_a_run_without_candidates_touches_no_service(
    offline_cfg_null: Config, stub: StubAtlasClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    _no_client(monkeypatch)  # the key is set, a connection would fail
    cfg = _default_atlas_cfg(offline_cfg_null)
    rd = run_pipeline(cfg)
    assert stub.metadata_calls == 0 and stub.calls == []
    assert pl.read_parquet(rd / "m2_variant.parquet").height == 0
    stored = json.loads((rd / "m2_backend.json").read_text(encoding="utf-8"))
    assert stored["name"] == "atlas" and stored["lookups"] == 0
    for key in ("model_version", "scorer_hash", "context_tracks_stored"):
        assert stored[key] is None, key
    assert stored["stats"]["candidates"] == 0
    block = json.loads((rd / "manifest.json").read_text(encoding="utf-8"))["backend"]
    assert block["name"] == "atlas" and block["model_version"] is None and block["lookups"] == 0
    record = json.loads((rd / "stages" / "m2_lookup.json").read_text(encoding="utf-8"))
    assert record["status"] == "ok" and record["rows"]["m2_variant.parquet"] == 0
    assert not cfg.runtime.cache_dir.exists()
