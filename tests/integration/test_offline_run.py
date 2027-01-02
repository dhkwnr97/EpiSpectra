# The test bodies from the task brief are kept verbatim and leave parameters unannotated.
# pyright: reportMissingParameterType=false, reportUnknownParameterType=false
# pyright: reportUnknownArgumentType=false, reportUnknownVariableType=false
"""Complete offline runs on synthetic data: outputs, resume, failures and the run log."""

import json
import logging
import shutil
import subprocess
import sys
from collections.abc import Callable, Sequence
from datetime import datetime, tzinfo
from pathlib import Path
from typing import Any

import polars as pl
import pytest
from click.testing import Result

from epispectra import pipeline
from epispectra.config import Config, config_hash, load_config
from epispectra.pipeline import (
    STAGE_FUNCS,
    STAGE_INPUTS,
    STAGE_SECTIONS,
    STAGES,
    RunContext,
    UsageError,
    dry_run_report,
    run_pipeline,
)
from epispectra.provenance import StageRecord, sha256_file
from epispectra.schemas import (
    M0_VARIANTS,
    M1_LOCI,
    M1_VARIANTS,
    M3_CONTEXT,
    M4_LINKS,
    M5_POSTERIOR,
    validate_columns,
)
from tests.fixtures.runs import latest_run_dir, raising_stage, with_patch, write_yaml

OFFLINE_STAGES = (
    "m0", "m1_bf", "m3", "m4", "m1_pass1", "m2_lookup", "m5", "m2_motifs", "m2_live", "m6"
)


def test_offline_run_end_to_end(offline_cfg):
    rd = run_pipeline(offline_cfg)
    loci, post = pl.read_parquet(rd / "m5_loci.parquet"), pl.read_parquet(rd / "m5_posterior.parquet")
    assert loci.height == 5
    for name, cols in (("m0_variants", M0_VARIANTS), ("m1_loci", M1_LOCI), ("m1_variants", M1_VARIANTS),
                       ("m3_context", M3_CONTEXT), ("m4_links", M4_LINKS), ("m5_posterior", M5_POSTERIOR)):
        validate_columns(pl.read_parquet(rd / f"{name}.parquet"), cols, name)
    assert all(abs(s - 1) <= 1e-9 for s in post.group_by("locus_id").agg(pl.col("alpha").sum())["alpha"])
    assert all("backend_missing" in f for f in post["flags"])
    m = json.loads((rd / "manifest.json").read_text())
    assert m["backend"]["lookups"] == 0 and m["seed"] == 20270101 and set(m["stages"]) >= {"m0", "m1_bf", "m3", "m4", "m1_pass1", "m5"}
    assert (rd / "config.resolved.yaml").exists()


def test_planted_causal_is_top_in_each_locus(offline_cfg, planted):
    rd = run_pipeline(offline_cfg)
    top = pl.read_parquet(rd / "m5_posterior.parquet").filter(pl.col("rank") == 1)
    m0 = pl.read_parquet(rd / "m0_variants.parquet")
    found = top.join(m0.select("variant_id", "chrom", "pos"), on="variant_id", how="left")
    assert sorted(found.select("chrom", "pos").rows()) == sorted((x.chrom, x.causal_pos) for x in planted)


def test_rerun_is_identical_and_resume_skips(offline_cfg):                  # spec test 10
    a = run_pipeline(offline_cfg); b = run_pipeline(offline_cfg)  # noqa: E702
    for name in ("m0_variants", "m1_variants", "m3_context", "m4_links", "m5_posterior", "m5_loci"):
        assert pl.read_parquet(a / f"{name}.parquet").equals(pl.read_parquet(b / f"{name}.parquet"))
    before = (b / "stages" / "m0.json").read_text()
    assert run_pipeline(offline_cfg, resume=True) == b and (b / "stages" / "m0.json").read_text() == before


def test_threads_1_and_10_agree(offline_cfg):                               # spec test 10
    tables = [
        pl.read_parquet(run_pipeline(with_patch(offline_cfg, runtime={"threads": n})) / "m5_posterior.parquet")
        for n in (1, 10)
    ]
    assert tables[0].height > 0 and tables[0].equals(tables[1])


def test_failed_stage_is_not_recorded_ok(offline_cfg, monkeypatch):
    monkeypatch.setitem(STAGE_FUNCS, "m4", raising_stage)
    with pytest.raises(RuntimeError):
        run_pipeline(offline_cfg)
    rd = latest_run_dir(offline_cfg)
    assert json.loads((rd / "stages" / "m4.json").read_text())["status"] == "failed"
    assert not (rd / "m4_links.parquet").exists() and (rd / "manifest.json").exists()


def _hashes(*roots: Path, without: tuple[Path, ...] = ()) -> dict[Path, str]:
    """The hash of every file below ``roots``, leaving out the directories ``without``."""
    return {
        path: sha256_file(path)
        for root in roots
        for path in root.rglob("*")
        if path.is_file() and not any(path.is_relative_to(other) for other in without)
    }


def test_outputs_stay_under_out_dir(offline_cfg, tmp_path, monkeypatch):
    work = tmp_path / "cwd"
    work.mkdir()
    monkeypatch.chdir(work)
    runtime = offline_cfg.runtime
    roots = (tmp_path, offline_cfg.reference.genome.parent)
    before = _hashes(*roots)
    assert offline_cfg.input.sumstats in before and offline_cfg.reference.genome in before
    run_pipeline(offline_cfg)
    assert _hashes(*roots, without=(runtime.out_dir, runtime.cache_dir)) == before


# --- stage tables ----------------------------------------------------------------


def test_m0_table_is_the_synth_m0_fixture(offline_cfg: Config, synth_m0: pl.DataFrame) -> None:
    rd = run_pipeline(offline_cfg, stages=["m0"])
    assert pl.read_parquet(rd / "m0_variants.parquet").equals(synth_m0)


def test_stage_tables_match_the_records_of_the_stages(offline_cfg: Config) -> None:
    assert tuple(s for s in STAGES if s in STAGE_FUNCS) == OFFLINE_STAGES
    assert set(STAGE_SECTIONS) == set(STAGE_INPUTS) == set(STAGE_FUNCS)
    rd = run_pipeline(offline_cfg)
    ctx = RunContext(offline_cfg, rd, logging.getLogger("test"))
    for name in OFFLINE_STAGES:
        record = ctx.read_json(f"stages/{name}.json")
        assert record["stage"] == name
        assert record["config_hash"] == config_hash(offline_cfg, STAGE_SECTIONS[name])
        assert record["input_hashes"] == {
            key: sha256_file(path) for key, path in STAGE_INPUTS[name](ctx).items()
        }


@pytest.mark.parametrize("module", ["m0.harmonize", "m1.finemap", "m5.estimate", "m5.integrate", "pipeline", "cli"])
def test_modules_import_in_any_order(module: str) -> None:
    code = f"import epispectra.{module}; from epispectra.pipeline import STAGE_FUNCS; print(len(STAGE_FUNCS))"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == str(len(OFFLINE_STAGES))


# --- run directory and resume ----------------------------------------------------


class _FrozenClock(datetime):
    """``datetime`` whose ``now`` stands still."""

    @classmethod
    def now(cls, tz: tzinfo | None = None) -> "_FrozenClock":
        return cls(2027, 1, 1, 0, 0, 59, tzinfo=tz)


def test_runs_of_the_same_second_get_their_own_directories(
    offline_cfg: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(pipeline, "datetime", _FrozenClock)
    runs = [run_pipeline(offline_cfg, stages=[]) for _ in range(3)]
    stamps = [run.name.partition("_")[0] for run in runs]
    assert stamps == ["20270101T000059Z", "20270101T000100Z", "20270101T000101Z"]
    assert run_pipeline(offline_cfg, stages=[], resume=True) == runs[-1]


def _run_hash(cfg: Config) -> str:
    return run_pipeline(cfg, stages=[]).name.rpartition("_")[2]


def test_hash_part_of_the_run_id(offline_cfg: Config, tmp_path: Path) -> None:
    base = _run_hash(offline_cfg)
    places = {"threads": 1, "out_dir": tmp_path / "other", "cache_dir": tmp_path / "other_cache"}
    for key, value in places.items():
        assert _run_hash(with_patch(offline_cfg, runtime={key: value})) == base, key
    assert _run_hash(with_patch(offline_cfg, runtime={"seed": 1})) != base
    assert _run_hash(with_patch(offline_cfg, cards={"max_cards": 1})) != base
    with offline_cfg.input.sumstats.open("a", encoding="utf-8") as handle:
        handle.write("\n")
    assert _run_hash(offline_cfg) != base


def test_resume_without_an_earlier_run_is_an_error(offline_cfg: Config) -> None:
    with pytest.raises(FileNotFoundError, match="no earlier run"):
        run_pipeline(offline_cfg, resume=True)
    run_pipeline(with_patch(offline_cfg, runtime={"seed": 1}), stages=[])
    with pytest.raises(FileNotFoundError, match="no earlier run"):
        run_pipeline(offline_cfg, resume=True)


def test_resume_with_another_thread_count(offline_cfg: Config) -> None:
    rd = run_pipeline(offline_cfg, stages=["m0"])
    other = with_patch(offline_cfg, runtime={"threads": 1})
    assert run_pipeline(other, stages=["m0"], resume=True) == rd
    assert load_config(rd / "config.resolved.yaml") == other


def _count_runs(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """A list to which the name of every stage that runs from now on is added."""
    calls: list[str] = []

    def wrap(name: str, run: Callable[[RunContext], StageRecord]) -> Callable[[RunContext], StageRecord]:
        def counted(ctx: RunContext) -> StageRecord:
            calls.append(name)
            return run(ctx)

        return counted

    for name, run in list(STAGE_FUNCS.items()):
        monkeypatch.setitem(STAGE_FUNCS, name, wrap(name, run))
    return calls


def test_resume_after_a_failure_runs_only_what_is_missing(
    offline_cfg: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    with monkeypatch.context() as patch:
        patch.setitem(STAGE_FUNCS, "m4", raising_stage)
        with pytest.raises(RuntimeError):
            run_pipeline(offline_cfg)
    calls = _count_runs(monkeypatch)
    rd = run_pipeline(offline_cfg, resume=True)
    assert calls == ["m4", "m1_pass1", "m2_lookup", "m5", "m2_motifs", "m2_live", "m6"]
    manifest = json.loads((rd / "manifest.json").read_text(encoding="utf-8"))
    assert {record["status"] for record in manifest["stages"].values()} == {"ok"}
    calls.clear()
    run_pipeline(offline_cfg, resume=True, stages=["m5", "m3"])
    assert calls == []


def test_a_changed_or_missing_input_is_not_fresh(
    offline_cfg: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    rd = run_pipeline(offline_cfg)
    calls = _count_runs(monkeypatch)
    (rd / "m1_bf.parquet").unlink()
    run_pipeline(offline_cfg, resume=True)
    # m1_bf writes the same bytes again, so the stages that read it stay fresh; m6 also
    # reads the stage record, which is new.
    assert calls == ["m1_bf", "m6"]
    calls.clear()
    (rd / "m3_groups.json").unlink()
    with pytest.raises(FileNotFoundError):
        run_pipeline(offline_cfg, resume=True, stages=["m4"])
    assert calls == ["m4"]
    record = json.loads((rd / "stages" / "m4.json").read_text(encoding="utf-8"))
    assert record["status"] == "failed" and "m3_groups" not in record["input_hashes"]


# --- failures --------------------------------------------------------------------


def test_failure_leaves_no_output_of_the_stage(
    offline_cfg: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    rd = run_pipeline(offline_cfg)
    (rd / "m4_variant.parquet").unlink()  # m4 is no longer fresh; m4_links.parquet is left
    with monkeypatch.context() as patch:

        def fail(ctx: RunContext) -> StageRecord:
            raise RuntimeError("before any output")

        patch.setitem(STAGE_FUNCS, "m4", fail)
        with pytest.raises(RuntimeError, match="before any output"):
            run_pipeline(offline_cfg, resume=True)
    assert not (rd / "m4_links.parquet").exists()
    record = json.loads((rd / "stages" / "m4.json").read_text(encoding="utf-8"))
    assert record["outputs"] == {} and record["rows"] == {}
    assert record["warnings"] == ["RuntimeError: before any output"]
    assert set(record["input_hashes"]) == {"m1_bf", "m0_variants", "m3_groups", "bundle_manifest"}
    manifest = json.loads((rd / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["stages"]["m4"]["status"] == "failed" and manifest["n_loci"] == 5


def test_manifest_counts_the_kept_loci_before_pass1(offline_cfg: Config) -> None:
    def n_loci(stages: list[str]) -> int:
        rd = run_pipeline(offline_cfg, stages=stages)
        return json.loads((rd / "manifest.json").read_text(encoding="utf-8"))["n_loci"]

    assert n_loci(["m0"]) == 0
    assert n_loci(["m0", "m1_bf"]) == 5


def test_manifest_names_the_bundle(offline_cfg: Config) -> None:
    rd = run_pipeline(offline_cfg, stages=[])
    manifest = json.loads((rd / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["bundle_version"] == "2.0.0-mini"
    assert manifest["theta_frozen_version"] == "prespecified"
    assert manifest["backend"]["name"] == "none"


def test_lookup_backend_fails_before_any_stage(offline_cfg: Config) -> None:
    cfg = with_patch(offline_cfg, sequence={"backend": "atlas"})
    with pytest.raises(UsageError, match="ALPHAGENOME_API_KEY"):
        run_pipeline(cfg)
    assert not cfg.runtime.out_dir.exists()


def _without_file(cfg: Config, name: str) -> Config:
    missing = cfg.runtime.out_dir.parent / "absent"
    section = "input" if name == "sumstats" else "reference"
    return with_patch(cfg, **{section: {name: missing}})


@pytest.mark.parametrize("name", ["sumstats", "genome", "bundle"])
def test_missing_input_is_a_usage_error(offline_cfg: Config, name: str) -> None:
    cfg = _without_file(offline_cfg, name)
    with pytest.raises(UsageError, match=name):
        run_pipeline(cfg)
    assert not cfg.runtime.out_dir.exists()


def test_missing_chain_is_a_usage_error_for_hg19(offline_cfg: Config) -> None:
    cfg = with_patch(
        offline_cfg, input={"build": "hg19"}, reference={"chain": Path("absent.chain")}
    )
    with pytest.raises(UsageError, match="chain"):
        run_pipeline(cfg)


def test_unusable_bundle_is_a_usage_error(offline_cfg: Config) -> None:
    unknown = with_patch(offline_cfg, context={"groups": ["b_cel"]})
    with pytest.raises(UsageError, match="did you mean b_cell"):
        run_pipeline(unknown)
    (offline_cfg.reference.bundle / "genes.parquet").unlink()
    with pytest.raises(UsageError, match=r"genes\.parquet: missing"):
        run_pipeline(offline_cfg)


# --- log -------------------------------------------------------------------------


def test_api_key_is_in_no_file_of_the_run(
    offline_cfg: Config, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    key = "FAKE-KEY-9d1c"
    monkeypatch.setenv("ALPHAGENOME_API_KEY", key)

    def fail(ctx: RunContext) -> StageRecord:
        assert ctx.secrets == (key,)
        ctx.log.warning("using %s", key)
        raise RuntimeError(f"the server refused {key}")

    monkeypatch.setitem(STAGE_FUNCS, "m0", fail)
    with pytest.raises(RuntimeError):
        run_pipeline(offline_cfg)
    rd = latest_run_dir(offline_cfg)
    texts = {
        path.relative_to(rd).as_posix(): path.read_text(encoding="utf-8")
        for path in rd.rglob("*")
        if path.is_file()
    }
    assert set(texts) == {"config.resolved.yaml", "logs/run.log", "manifest.json", "stages/m0.json"}
    assert all(key not in text for text in texts.values())
    assert "the server refused [REDACTED]" in texts["logs/run.log"]
    assert "the server refused [REDACTED]" in texts["stages/m0.json"]
    stderr = capsys.readouterr().err
    assert key not in stderr and "the server refused [REDACTED]" in stderr


@pytest.mark.parametrize("fails", [False, True])
def test_log_is_closed_after_a_run(
    offline_cfg: Config, monkeypatch: pytest.MonkeyPatch, fails: bool
) -> None:
    seen: list[Any] = []
    real = STAGE_FUNCS["m0"]

    def spy(ctx: RunContext) -> StageRecord:
        seen.append(ctx.log)
        seen.extend(ctx.log.handlers)
        if fails:
            raise RuntimeError("stop")
        return real(ctx)

    monkeypatch.setitem(STAGE_FUNCS, "m0", spy)
    if fails:
        with pytest.raises(RuntimeError):
            run_pipeline(offline_cfg, stages=["m0"])
    else:
        run_pipeline(offline_cfg, stages=["m0"])
    log, *handlers = seen
    assert len(handlers) == 2 and log.handlers == []
    files = [h.stream for h in handlers if h.stream is not sys.stderr]
    assert len(files) == 1 and files[0].closed


def test_resume_appends_to_the_log(offline_cfg: Config) -> None:
    rd = run_pipeline(offline_cfg)
    first = (rd / "logs" / "run.log").read_text(encoding="utf-8")
    for name in OFFLINE_STAGES:
        assert sum(f"{name}: started" in line for line in first.splitlines()) == 1
    run_pipeline(offline_cfg, resume=True)
    both = (rd / "logs" / "run.log").read_text(encoding="utf-8")
    assert both.startswith(first) and both.count("up to date") == len(OFFLINE_STAGES)


def test_a_run_directory_with_brackets_in_its_path(
    offline_cfg: Config, tmp_path: Path, cli: Callable[[Sequence[str]], Result]
) -> None:
    """A path is a path and not a pattern, in which ``[ab]`` would mean one character."""
    place = tmp_path / "run [ab] x*y" if sys.platform != "win32" else tmp_path / "run [ab]"
    place.mkdir()
    sumstats = place / "sumstats.tsv"
    sumstats.write_bytes(offline_cfg.input.sumstats.read_bytes())
    bundle = place / "bundle"
    shutil.copytree(offline_cfg.reference.bundle, bundle)
    cfg = with_patch(
        offline_cfg,
        input={"sumstats": sumstats},
        reference={"bundle": bundle},
        runtime={"out_dir": place / "runs", "cache_dir": place / "cache"},
    )
    rd = run_pipeline(cfg)
    stages = json.loads((rd / "manifest.json").read_text(encoding="utf-8"))["stages"]
    assert {name: record["status"] for name, record in stages.items()} == dict.fromkeys(STAGES, "ok")
    plain = run_pipeline(offline_cfg)
    for name in ("m5_posterior.parquet", "m5_loci.parquet"):
        assert pl.read_parquet(rd / name, glob=False).equals(pl.read_parquet(plain / name))
    assert cli(["report", str(rd)]).exit_code == 0


# --- dry run ---------------------------------------------------------------------


def test_dry_run_report(offline_cfg: Config) -> None:
    for backend in ("none", "atlas"):
        cfg = with_patch(offline_cfg, sequence={"backend": backend})
        rd = run_pipeline(cfg, dry_run=True)
        report = dry_run_report(RunContext(cfg, rd, logging.getLogger("test")))
        variants = pl.read_parquet(rd / "m1_variants.parquet")
        n_candidates = variants.filter("is_candidate").height
        lookups = 0 if backend == "none" else n_candidates
        assert n_candidates > 0
        assert report == {
            "n_loci": 5,
            "n_window_variants": variants.height,
            "n_candidates": n_candidates,
            "expected_lookups": lookups,
            "hours_low": lookups / 20 / 3600,
            "hours_high": lookups / 1.5 / 3600,
        }


def test_config_file_gives_the_same_run(offline_cfg: Config, tmp_path: Path) -> None:
    assert load_config(write_yaml(tmp_path, offline_cfg)) == offline_cfg


def test_locally_built_files_are_part_of_the_bundle_identity(offline_cfg: Config) -> None:
    """Two bundles that differ only in ``local_files.json`` are two different inputs."""
    bundle_stages = ("m3", "m4", "m1_pass1", "m5")
    local = offline_cfg.reference.bundle / "local_files.json"

    def recorded(rd: Path) -> dict[str, dict[str, str]]:
        stages = json.loads((rd / "manifest.json").read_text(encoding="utf-8"))["stages"]
        return {
            name: {k: v for k, v in record["input_hashes"].items() if k.startswith("bundle_")}
            for name, record in stages.items()
        }

    rd = run_pipeline(offline_cfg)
    plain = recorded(rd)
    local.write_text("{}", encoding="utf-8")
    assert run_pipeline(offline_cfg, resume=True) == rd
    first = recorded(rd)
    local.write_text("{}\n", encoding="utf-8")
    run_pipeline(offline_cfg, resume=True)
    second = recorded(rd)
    for stage in bundle_stages:
        assert set(plain[stage]) == {"bundle_manifest"}
        assert set(first[stage]) == {"bundle_manifest", "bundle_local_files"}
        assert first[stage]["bundle_manifest"] == plain[stage]["bundle_manifest"]
        assert first[stage] != second[stage]
    assert plain["m0"] == second["m0"] == {}
    local.unlink()
    run_pipeline(offline_cfg, resume=True)
    assert recorded(rd) == plain
