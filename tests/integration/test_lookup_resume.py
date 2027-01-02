# The test bodies from the task brief are kept verbatim and leave parameters unannotated.
# pyright: reportMissingParameterType=false, reportUnknownParameterType=false
# pyright: reportUnknownArgumentType=false, reportUnknownVariableType=false
# pyright: reportUnknownLambdaType=false, reportUnknownMemberType=false
"""The lookup stage in the pipeline: tables, manifest, failures and resume."""

import json
import logging
import os
from collections.abc import Iterator, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from epispectra.config import Config
from epispectra.m2 import lookup
from epispectra.m2.backend import BackendAuthError, VariantScores
from epispectra.m2.cache import LookupCache
from epispectra.m2.fake import FakeBackend
from epispectra.m2.lookup import LookupFailed
from epispectra.pipeline import run_pipeline
from epispectra.provenance import RedactingFormatter, sha256_file
from epispectra.schemas import M2_TRACKS, M2_VARIANT
from tests.fixtures.runs import latest_run_dir, with_patch, write_yaml


@pytest.fixture
def fake_cfg(fake_cfg: Config) -> Config:
    """The shared ``fake_cfg`` with every variant of positive posterior as a candidate.

    The synthetic loci have one candidate each at the default coverage, and a network
    that is lost after 120 lookups needs more candidates than that.
    """
    return with_patch(fake_cfg, sequence={"candidate_coverage": 1.0})


def test_resume_after_network_loss(fake_cfg, monkeypatch):            # Review Focus 3
    down = FakeBackend(fail_after=120); monkeypatch.setattr(lookup, "make_backend", lambda cfg: down)  # noqa: E702
    monkeypatch.setattr(lookup.time, "sleep", lambda s: None)
    with pytest.raises(LookupFailed):
        run_pipeline(fake_cfg)
    rd = latest_run_dir(fake_cfg)
    assert json.loads((rd / "stages" / "m2_lookup.json").read_text())["status"] == "failed" and not (rd / "m2_variant.parquet").exists()
    up = FakeBackend(); monkeypatch.setattr(lookup, "make_backend", lambda cfg: up)  # noqa: E702
    assert run_pipeline(fake_cfg, resume=True) == rd
    n = pl.read_parquet(rd / "m1_variants.parquet").filter("is_candidate").height
    assert up.calls == n - 120 and json.loads((rd / "stages" / "m2_lookup.json").read_text())["status"] == "ok"
    assert json.loads((rd / "manifest.json").read_text())["backend"]["stats"]["cache_hits"] == 120


# --- further rules ---------------------------------------------------------------


def _json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _backend_block(run_dir: Path) -> dict[str, Any]:
    return _json(run_dir / "manifest.json")["backend"]


def _candidates(run_dir: Path) -> pl.DataFrame:
    return pl.read_parquet(run_dir / "m1_variants.parquet").filter("is_candidate")


def _use(monkeypatch: pytest.MonkeyPatch, backend: FakeBackend) -> FakeBackend:
    monkeypatch.setattr(lookup, "make_backend", lambda cfg: backend)
    return backend


def test_the_tables_of_a_run_without_a_backend(offline_cfg: Config) -> None:
    rd = run_pipeline(offline_cfg)
    variant = pl.read_parquet(rd / "m2_variant.parquet")
    tracks = pl.read_parquet(rd / "m2_tracks.parquet")
    ids = _candidates(rd)["variant_id"].to_list()
    assert variant["variant_id"].to_list() == ids and len(ids) > 0
    assert set(M2_VARIANT) <= set(variant.columns)
    assert variant["backend"].unique().to_list() == ["none"] and variant["backend_missing"].all()
    for name in ("avi", "ag_impact", "model_version", "status"):
        assert variant[name].null_count() == len(ids), name
    assert tracks.height == 0 and tracks.columns == [*M2_TRACKS, "scorer", "target"]
    block = _backend_block(rd)
    assert block["name"] == "none" and block["lookups"] == 0
    assert block["model_version"] is None and block["scorer_hash"] is None
    assert block["stats"]["candidates"] == len(ids) and block["context_tracks_stored"] is None
    assert not offline_cfg.runtime.cache_dir.exists()


def test_the_tables_have_the_same_types_with_and_without_a_backend(
    offline_cfg: Config, fake_cfg: Config, with_fake: FakeBackend
) -> None:
    without, with_one = run_pipeline(offline_cfg), run_pipeline(fake_cfg)
    for name in ("m2_variant", "m2_tracks"):
        a = pl.read_parquet(without / f"{name}.parquet")
        b = pl.read_parquet(with_one / f"{name}.parquet")
        assert a.schema == b.schema, name


def test_a_run_with_a_backend(fake_cfg: Config, with_fake: FakeBackend) -> None:
    rd = run_pipeline(fake_cfg)
    ids = _candidates(rd)["variant_id"].to_list()
    variant = pl.read_parquet(rd / "m2_variant.parquet")
    tracks = pl.read_parquet(rd / "m2_tracks.parquet")
    assert variant["variant_id"].to_list() == ids and not variant["backend_missing"].any()
    assert tracks.filter(pl.col("selected_by").str.contains("context")).height > 0
    # m5 takes the scores from the table of the stage.
    post = pl.read_parquet(rd / "m5_posterior.parquet")
    joined = post.join(variant.select("variant_id", score="ag_impact"), on="variant_id")
    assert joined["ag_impact"].to_list() == pytest.approx(joined["score"].to_list())
    assert not any("backend_missing" in f for f in post["flags"]) and (post["ag_impact"] > 0).any()

    block = _backend_block(rd)
    assert block["name"] == "fake" and block["model_version"] == "fake-1-seed0"
    assert block["scorer_hash"] == with_fake.track_table().hash()
    assert block["lookups"] == len(ids) == with_fake.calls
    assert block["stats"]["lookups"] == len(ids) and block["cache_hits"] == 0
    assert block["context_tracks_stored"] is True and block["context_tracks_omitted"] is None
    record = _json(rd / "stages" / "m2_lookup.json")
    assert record["counts"]["context_tracks_stored"] == 1 and record["warnings"] == []
    assert (fake_cfg.runtime.cache_dir / "lookups.sqlite").is_file()


def test_the_manifest_block_of_a_resume_that_skips_the_stage(
    fake_cfg: Config, with_fake: FakeBackend
) -> None:
    rd = run_pipeline(fake_cfg)
    block, calls = _backend_block(rd), with_fake.calls
    (rd / "manifest.json").unlink()
    assert run_pipeline(fake_cfg, resume=True) == rd
    assert with_fake.calls == calls and _backend_block(rd) == block
    log = (rd / "logs" / "run.log").read_text(encoding="utf-8")
    assert "m2_lookup: skipped, up to date" in log
    run_pipeline(fake_cfg, resume=True, stages=["m0"])
    assert _backend_block(rd) == block


def test_a_later_run_asks_for_nothing(fake_cfg: Config, with_fake: FakeBackend) -> None:
    first = run_pipeline(fake_cfg)
    calls = with_fake.calls
    second = run_pipeline(fake_cfg)
    assert second != first and with_fake.calls == calls
    block = _backend_block(second)
    assert block["lookups"] == 0 and block["cache_hits"] == calls


def test_the_manifest_of_a_failed_lookup_claims_no_count(
    fake_cfg: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    _use(monkeypatch, FakeBackend(fail_after=0))
    monkeypatch.setattr(lookup.time, "sleep", lambda s: None)
    with pytest.raises(LookupFailed):
        run_pipeline(fake_cfg)
    block = _backend_block(latest_run_dir(fake_cfg))
    assert block["name"] == "atlas" and block["lookups"] is None


class _Stops(FakeBackend):
    """Raises ``error`` once it has given ``after`` results."""

    def __init__(self, error: BaseException, after: int) -> None:
        super().__init__()
        self.error, self.after = error, after

    def score_variants(self, variant_ids: Sequence[str]) -> Iterator[VariantScores]:
        for scores in super().score_variants(variant_ids):
            if self.calls > self.after:
                raise self.error
            yield scores


@pytest.mark.parametrize("error", [KeyboardInterrupt(), BackendAuthError("the key was refused")])
def test_a_stopped_lookup_keeps_what_it_received(
    fake_cfg: Config, monkeypatch: pytest.MonkeyPatch, error: BaseException
) -> None:
    closed: list[bool] = []
    close = LookupCache.close

    def spy(cache: LookupCache) -> None:
        closed.append(True)
        close(cache)

    monkeypatch.setattr(LookupCache, "close", spy)
    # Beyond a written batch of the cache (200) and of the backend (500), with a rest.
    _use(monkeypatch, _Stops(error, after=730))
    with pytest.raises(type(error)):
        run_pipeline(fake_cfg)
    rd = latest_run_dir(fake_cfg)
    assert closed == [True]
    assert _json(rd / "stages" / "m2_lookup.json")["status"] == "failed"
    assert not (rd / "m2_variant.parquet").exists() and not (rd / "m2_tracks.parquet").exists()

    up = _use(monkeypatch, FakeBackend())
    assert run_pipeline(fake_cfg, resume=True) == rd
    n = _candidates(rd).height
    assert up.calls == n - 730 and _backend_block(rd)["cache_hits"] == 730
    assert pl.read_parquet(rd / "m2_variant.parquet").height == n


def _assert_no_context_rows(run_dir: Path, reason: str, words: str) -> None:
    tracks = pl.read_parquet(run_dir / "m2_tracks.parquet")
    assert tracks.height > 0
    assert not tracks["selected_by"].str.contains("context").any()
    block = _backend_block(run_dir)
    assert block["context_tracks_stored"] is False and block["context_tracks_omitted"] == reason
    record = _json(run_dir / "stages" / "m2_lookup.json")
    assert record["counts"]["context_tracks_stored"] == 0
    assert len(record["warnings"]) == 1 and words in record["warnings"][0]
    log = (run_dir / "logs" / "run.log").read_text(encoding="utf-8")
    assert log.count("context tracks are not stored") == 1
    assert "WARNING m2_lookup: context tracks are not stored" in log


def test_context_tracks_are_not_stored_for_all_groups(
    fake_cfg: Config, with_fake: FakeBackend
) -> None:
    rd = run_pipeline(with_patch(fake_cfg, context={"groups": ["all"]}))
    _assert_no_context_rows(rd, "groups_all", '"all"')


def test_context_tracks_are_not_stored_beyond_the_row_limit(
    fake_cfg: Config, with_fake: FakeBackend, monkeypatch: pytest.MonkeyPatch
) -> None:
    rd = run_pipeline(fake_cfg)
    n = _candidates(rd).height
    in_context = int(
        lookup.track_in_context(
            with_fake.track_table(), lookup.Bundle(fake_cfg.reference.bundle), ["b_cell"]
        ).sum()
    )
    scores = pl.read_parquet(rd / "m2_variant.parquet")["ag_impact"]

    monkeypatch.setattr(lookup, "MAX_TRACK_ROWS", n * (in_context + 50))  # not above
    at_limit = run_pipeline(fake_cfg)
    assert _backend_block(at_limit)["context_tracks_stored"] is True
    monkeypatch.setattr(lookup, "MAX_TRACK_ROWS", n * (in_context + 50) - 1)
    above = run_pipeline(fake_cfg)
    _assert_no_context_rows(above, "track_rows_limit", "more than")
    assert pl.read_parquet(above / "m2_variant.parquet")["ag_impact"].equals(scores)


def test_context_max_without_a_track_in_context_stops_before_any_lookup(
    fake_cfg: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = _use(monkeypatch, FakeBackend(groups=("hepatocyte",)))
    cfg = with_patch(fake_cfg, prior={"ag_source": "context_max"})
    with pytest.raises(ValueError, match="no track in the groups b_cell") as caught:
        run_pipeline(cfg)
    assert '"all"' in str(caught.value) and 'sequence.backend to "none"' in str(caught.value)
    assert backend.calls == 0
    rd = latest_run_dir(cfg)
    assert _json(rd / "stages" / "m2_lookup.json")["status"] == "failed"
    assert not (rd / "m2_variant.parquet").exists()


def test_context_max_with_all_groups_scores_from_every_track(
    fake_cfg: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    _use(monkeypatch, FakeBackend(groups=("hepatocyte",), has_avi=False))
    cfg = with_patch(fake_cfg, prior={"ag_source": "context_max"}, context={"groups": ["all"]})
    rd = run_pipeline(cfg)
    variant = pl.read_parquet(rd / "m2_variant.parquet")
    assert variant["ag_source"].unique().to_list() == ["context_max"]
    assert not variant["backend_missing"].any() and _backend_block(rd)["ag_source"] == "context_max"


def test_a_backend_without_a_key_exits_2_before_any_stage(
    fake_cfg: Config, cli, tmp_path: Path
) -> None:
    for name, said in (("atlas", "ALPHAGENOME_API_KEY"), ("live", "ALPHAGENOME_API_KEY")):
        cfg = with_patch(fake_cfg, sequence={"backend": name})
        res = cli(["run", str(write_yaml(tmp_path, cfg))])
        assert res.exit_code == 2 and said in res.stderr
        assert not cfg.runtime.out_dir.exists() and not cfg.runtime.cache_dir.exists()


def _transform_for_context_max(cfg: Config) -> None:
    """The bundle's transform made for ``context_max``, with the manifest brought in line."""
    path = cfg.reference.bundle / "ag_transform.json"
    path.write_bytes(json.dumps(_json(path) | {"source": "context_max"}).encode())
    manifest_path = cfg.reference.bundle / "bundle_manifest.json"
    manifest = _json(manifest_path)
    entry = {"sha256": sha256_file(path), "bytes": path.stat().st_size}
    manifest["files"][path.name] = entry
    manifest_path.write_bytes(json.dumps(manifest).encode())


def test_avi_on_a_context_max_transform_stops_before_any_lookup(
    fake_cfg: Config, with_fake: FakeBackend, cli, tmp_path: Path
) -> None:
    _transform_for_context_max(fake_cfg)
    with pytest.raises(ValueError, match="made for context_max") as caught:
        run_pipeline(fake_cfg)
    assert "prior.ag_source: context_max" in str(caught.value)
    assert with_fake.calls == 0 and not fake_cfg.runtime.cache_dir.exists()
    rd = latest_run_dir(fake_cfg)
    assert _json(rd / "stages" / "m2_lookup.json")["status"] == "failed"
    assert not (rd / "m2_variant.parquet").exists()

    res = cli(["run", str(write_yaml(tmp_path, fake_cfg))])
    assert res.exit_code == 1 and "made for context_max" in res.stderr and with_fake.calls == 0

    way_out = with_patch(fake_cfg, prior={"ag_source": "context_max"})
    assert (run_pipeline(way_out) / "m5_posterior.parquet").is_file()


def test_a_context_max_transform_does_not_stop_a_run_without_lookups(
    offline_cfg: Config, offline_cfg_null: Config, with_fake: FakeBackend
) -> None:
    _transform_for_context_max(offline_cfg)
    assert (run_pipeline(offline_cfg) / "m5_posterior.parquet").is_file()
    # A backend, but no candidate.
    no_locus = with_patch(offline_cfg_null, sequence={"backend": "atlas"})
    assert (run_pipeline(no_locus) / "m5_posterior.parquet").is_file()
    assert with_fake.calls == 0


def _progress(run_dir: Path) -> list[str]:
    log = (run_dir / "logs" / "run.log").read_text(encoding="utf-8")
    return [line for line in log.splitlines() if "have a result" in line]


def test_the_log_has_a_progress_line_for_each_backend_batch(
    fake_cfg: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    _use(monkeypatch, FakeBackend())
    first = run_pipeline(fake_cfg)
    ids = _candidates(first)["variant_id"].to_list()
    n = len(ids)
    ends = [*range(500, n, 500), n]
    lines = _progress(first)
    assert [line.split(" UTC ")[1] for line in lines] == [
        f"INFO m2_lookup: {end} of {n} candidates have a result, 0 failed, 0 not in backend"
        for end in ends
    ]
    assert _progress(run_pipeline(fake_cfg)) == []  # from the cache alone

    # Another model version, so another part of the cache.
    _use(monkeypatch, FakeBackend(seed=1, missing={ids[0]}, fail={ids[1]: 99}))
    monkeypatch.setattr(lookup.time, "sleep", lambda s: None)
    lines = _progress(run_pipeline(fake_cfg))
    assert len(lines) == len(ends)
    assert lines[-1].endswith(
        f"{n - 1} of {n} candidates have a result, 1 failed, 1 not in backend"
    )
    assert not any("chr" in line or "request failed" in line for line in lines)


_NO_LIVE = (
    "tier 2 was skipped: no live backend (set ALPHAGENOME_API_KEY and run again with --resume)"
)


def _warnings_of_the_log(run_dir: Path) -> list[str]:
    log = (run_dir / "logs" / "run.log").read_text(encoding="utf-8")
    return [line.split(" WARNING ")[1] for line in log.splitlines() if " WARNING " in line]


def test_failed_lookups_are_warned_about_and_asked_again_by_a_new_run(
    fake_cfg: Config, monkeypatch: pytest.MonkeyPatch, cli, tmp_path: Path
) -> None:
    monkeypatch.setattr(lookup.time, "sleep", lambda s: None)
    ids = _candidates(run_pipeline(fake_cfg, dry_run=True))["variant_id"].to_list()
    n = len(ids)
    _use(monkeypatch, FakeBackend(fail=dict.fromkeys(ids[:2], 99)))
    rd = run_pipeline(fake_cfg)
    record = _json(rd / "stages" / "m2_lookup.json")
    assert record["status"] == "ok" and len(record["warnings"]) == 1
    warning = record["warnings"][0]
    for part in (f"2 of {n} lookups failed", "no score", "without --resume"):
        assert part in warning, part
    # The run has tier 2 targets and no live backend: that line is the only other warning.
    assert _warnings_of_the_log(rd) == [f"m2_lookup: {warning}", f"{_NO_LIVE}"]

    # What the warning says: a resume skips the finished stage, a new run asks for the two.
    up = _use(monkeypatch, FakeBackend())
    run_pipeline(fake_cfg, resume=True)
    assert up.calls == 0
    res = cli(["run", str(write_yaml(tmp_path, fake_cfg))])
    assert res.exit_code == 0 and up.calls == 2
    again = Path(res.stdout.strip().splitlines()[-1])
    assert again != rd and _backend_block(again)["stats"]["failed"] == 0
    assert _json(again / "stages" / "m2_lookup.json")["warnings"] == []


def test_a_result_that_does_not_fit_is_named_in_the_log(
    fake_cfg: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Short(FakeBackend):
        def score_variants(self, variant_ids: Sequence[str]) -> Iterator[VariantScores]:
            for at, scores in enumerate(super().score_variants(variant_ids)):
                if at >= 3 and len(variant_ids) > 3:
                    yield scores
                    continue
                first, *rest = scores.blocks
                assert first.quantile is not None
                short = type(first)(first.scorer, first.raw[:2], first.quantile[:2])
                yield VariantScores(scores.variant_id, "ok", (short, *rest), avi=scores.avi)

    monkeypatch.setattr(lookup.time, "sleep", lambda s: None)
    _use(monkeypatch, Short())
    rd = run_pipeline(fake_cfg)
    said = [line for line in _warnings_of_the_log(rd) if "does not fit" in line]
    assert len(said) == 1 and "scorer 'ATAC' has 2 values for 6 tracks" in said[0]
    stats = _backend_block(rd)["stats"]
    assert stats["failed"] > 3  # the first three of every batch


def _cache_line(run_dir: Path) -> str:
    log = (run_dir / "logs" / "run.log").read_text(encoding="utf-8")
    lines = [line for line in log.splitlines() if "cache file" in line]
    assert len(lines) == 1 and " INFO m2_lookup: cache file " in lines[0]
    return lines[0].split("cache file ")[1]


def _as_logged(path: str) -> str:
    """``path`` as the log writes it, without the home path and the user name."""
    record = logging.makeLogRecord({"msg": path})
    return RedactingFormatter("%(message)s").format(record)


@pytest.mark.parametrize("at_home", [False, True])
def test_the_log_says_where_the_cache_is_and_no_shared_file_does(
    fake_cfg: Config,
    with_fake: FakeBackend,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    at_home: bool,
) -> None:
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    if at_home:
        for name in ("HOME", "USERPROFILE"):
            monkeypatch.setenv(name, str(work))
    cfg = with_patch(fake_cfg, runtime={"cache_dir": Path("cache")})
    rd = run_pipeline(cfg)
    path = work / "cache" / "lookups.sqlite"
    # As the manifest writes its paths: relative to out_dir, without the user name.
    shown = Path(os.path.relpath(path.resolve(), cfg.runtime.out_dir.resolve())).as_posix()
    assert path.is_file() and shown.endswith("work/cache/lookups.sqlite")
    assert _cache_line(rd) == _as_logged(shown)
    assert str(path) not in _cache_line(rd) and path.as_posix() not in _cache_line(rd)
    for name in ("stages/m2_lookup.json", "m2_backend.json", "manifest.json"):
        assert "lookups.sqlite" not in (rd / name).read_text(encoding="utf-8"), name


def test_the_log_names_a_cache_inside_the_out_dir_from_there(
    fake_cfg: Config, with_fake: FakeBackend
) -> None:
    out_dir = fake_cfg.runtime.out_dir
    cfg = with_patch(fake_cfg, runtime={"cache_dir": out_dir / "kept" / "cache"})
    assert _cache_line(run_pipeline(cfg)) == "kept/cache/lookups.sqlite"


class _WithoutSomeAvi(FakeBackend):
    """Finds every variant, but gives every ``step``-th one no AVI score."""

    def __init__(self, step: int) -> None:
        super().__init__()
        self.step, self.bare = step, 0

    def score_variants(self, variant_ids: Sequence[str]) -> Iterator[VariantScores]:
        for i, scores in enumerate(super().score_variants(variant_ids)):
            bare = i % self.step == 0
            self.bare += bare
            yield replace(scores, avi=None) if bare else scores


@pytest.mark.parametrize(("step", "warned"), [(1, True), (10, True), (40, False)])
def test_found_variants_without_a_score_are_recorded_and_warned_of(
    fake_cfg: Config, monkeypatch: pytest.MonkeyPatch, step: int, warned: bool
) -> None:
    backend = _WithoutSomeAvi(step)
    monkeypatch.setattr(lookup, "make_backend", lambda cfg: backend)  # pyright: ignore[reportUnknownLambdaType]
    monkeypatch.setattr(lookup, "make_live", lambda cfg: None)  # pyright: ignore[reportUnknownLambdaType]
    rd = run_pipeline(fake_cfg, ["m0", "m1_bf", "m3", "m4", "m1_pass1", "m2_lookup"])
    record = _json(rd / "stages" / "m2_lookup.json")
    counts = record["counts"]
    assert record["status"] == "ok" and counts["no_score"] == backend.bare > 0
    assert (backend.bare > 0.05 * counts["candidates"]) == warned  # the case is what it says
    found = [text for text in record["warnings"] if "without the score" in text]
    assert len(found) == warned
    if found:
        assert found[0].startswith(f"{backend.bare} of {counts['candidates']} candidates")
        assert found[0] in (rd / "logs" / "run.log").read_text(encoding="utf-8")


def _transform_scale(cfg: Config, scale: str) -> None:
    """The bundle's transform with another input scale, the manifest brought in line."""
    path = cfg.reference.bundle / "ag_transform.json"
    path.write_bytes(json.dumps(_json(path) | {"input_scale": scale}).encode())
    manifest_path = cfg.reference.bundle / "bundle_manifest.json"
    manifest = _json(manifest_path)
    manifest["files"][path.name] = {"sha256": sha256_file(path), "bytes": path.stat().st_size}
    manifest_path.write_bytes(json.dumps(manifest).encode())


def test_an_avi_score_that_is_no_quantile_stops_the_stage_and_keeps_the_cache(
    fake_cfg: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    ids = _candidates(run_pipeline(fake_cfg, dry_run=True))["variant_id"].to_list()
    backend = FakeBackend()
    backend.plant(ids[5], avi=37.5)
    _use(monkeypatch, backend)
    with pytest.raises(ValueError, match=r"ag_transform\.json") as caught:
        run_pipeline(fake_cfg)
    assert '"quantile"' in str(caught.value) and "37.5" in str(caught.value)
    rd = latest_run_dir(fake_cfg)
    record = _json(rd / "stages" / "m2_lookup.json")
    assert record["status"] == "failed" and "ag_transform.json" in record["warnings"][0]
    assert not (rd / "m2_variant.parquet").exists() and backend.calls == 6

    _transform_scale(fake_cfg, "phred")  # the corrected file of the bundle
    second = run_pipeline(fake_cfg)
    assert backend.calls == len(ids)  # nothing that was received is asked for again
    assert _backend_block(second)["stats"]["cache_hits"] == 6
