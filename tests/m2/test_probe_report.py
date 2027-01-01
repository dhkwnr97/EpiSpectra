"""Tests for scripts/v2/probe_atlas.py. Every score here is synthetic."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

import anndata
import numpy as np
import pandas as pd
import pytest
from alphagenome.data import genome

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "v2" / "probe_atlas.py"
FAKE_KEY = "FAKE-KEY-9d1c"


def _load_script() -> ModuleType:
    """Load the probe by path: ``scripts/`` is not a package."""
    spec = importlib.util.spec_from_file_location("probe_atlas", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


probe = _load_script()
build_report: Callable[..., dict[str, Any]] = probe.build_report
main: Callable[[list[str]], int] = probe.main


@dataclass(frozen=True)
class _ScorerMetadata:
    name: str
    is_signed: bool
    track_metadata: pd.DataFrame


def _ref_base(position: int) -> str:
    return "ACGT"[position % 4]


def _service_error() -> TimeoutError:
    return TimeoutError(f"deadline exceeded for key {os.environ.get('ALPHAGENOME_API_KEY', '')}")


# The track counts the real service reported (22 scorers, 9440 tracks).
TRACKS = {
    "AVI_SCORE": 1,
    "AVI_SCORE_FEATURE_IMPORTANCE": 18,
    "AVI_SCORE_MODEL_FEATURES": 18,
    "CHIP_HISTONE_ACTIVE": 1116,
    "ATAC_ACTIVE": 167,
    "CAGE_ACTIVE": 546,
    "CHIP_TF_ACTIVE": 1617,
    "DNASE_ACTIVE": 305,
    "PROCAP_ACTIVE": 12,
    "CHIP_HISTONE": 1116,
    "ATAC": 167,
    "CAGE": 546,
    "CHIP_TF": 1617,
    "DNASE": 305,
    "PROCAP": 12,
    "CONTACT_MAPS": 28,
    "SPLICE_SITES": 2,
    "SPLICE_SITE_USAGE": 367,
    "RNA_SEQ_ACTIVE": 371,
    "RNA_SEQ": 371,
    "POLYADENYLATION": 371,
    "SPLICE_JUNCTIONS": 367,
}
GENE_SCORERS = {"RNA_SEQ", "RNA_SEQ_ACTIVE"}  # two gene rows per variant here
SIGNED = {"AVI_SCORE_FEATURE_IMPORTANCE", "ATAC", "RNA_SEQ"}
NO_QUANTILES = {"CONTACT_MAPS"}
NO_ONTOLOGY = {name for name in TRACKS if name.startswith("AVI")} | {"CONTACT_MAPS", "SPLICE_SITES"}

# The client's receive limit, and the real response size: about 65 MB per 96 variants.
LIMIT = 4_194_304
BYTES_PER_TRACK = 65_000_000 / 96 / sum(TRACKS.values())


@dataclass(frozen=True)
class _Call:
    max_workers: int
    variants: list[genome.Variant]
    scorers: list[str]
    ontology_terms: list[str] | None


class FakeAtlasClient:
    """Answers the three AtlasClient calls the probe makes, with seeded numbers.

    Like the real client, it fails when the response to one RPC (one variant, or
    one 32 bp chunk of an interval) is larger than the gRPC receive limit.
    """

    def __init__(
        self,
        extra_scorer: str | None = None,
        fail_lookups: bool = True,
        fail_workers: int | None = None,
        fail_intervals: Sequence[int] = (),
        fail_metadata: bool = False,
        fail_scorers: Sequence[str] = (),
        empty_scorers: Sequence[str] = (),
    ) -> None:
        self.tracks = dict(TRACKS)
        if extra_scorer is not None:  # it stands in for every AVI scorer
            self.tracks = {n: k for n, k in TRACKS.items() if not n.startswith("AVI")}
            self.tracks[extra_scorer] = 1
        self.fail_lookups = fail_lookups
        self.fail_workers = fail_workers
        self.fail_intervals = set(fail_intervals)
        self.fail_metadata = fail_metadata
        self.fail_scorers = set(fail_scorers)
        # Scorers whose interval queries succeed and return nothing.
        self.empty_scorers = set(empty_scorers)
        self.intervals: list[genome.Interval] = []
        self.interval_scorers: list[list[str]] = []
        self.calls: list[_Call] = []  # every query_variants call
        self.looked_up: list[genome.Variant] = []

    def scorer_metadata(self) -> dict[str, _ScorerMetadata]:
        if self.fail_metadata:
            raise _service_error()
        return {
            name: _ScorerMetadata(name, name in SIGNED, self._var(name)) for name in self.tracks
        }

    def query_interval(
        self,
        interval: genome.Interval,
        *,
        requested_scorers: Sequence[str],
        ontology_terms: Sequence[str] | None = None,
        progress_bar: bool = True,
        max_workers: int = 10,
    ) -> dict[str, anndata.AnnData]:
        self.intervals.append(interval)
        self.interval_scorers.append(list(requested_scorers))
        if len(self.intervals) - 1 in self.fail_intervals:
            raise _service_error()
        variants = [
            genome.Variant(interval.chromosome, position, _ref_base(position), alt)
            for position in range(interval.start + 1, interval.end + 1)
            for alt in "ACGT"
            if alt != _ref_base(position)
        ]
        assert interval.width <= 32  # one RPC
        self._check_size(len(variants), requested_scorers, ontology_terms)
        if set(requested_scorers) <= self.empty_scorers:
            return {}
        return self._scores(variants, requested_scorers, ontology_terms)

    def query_variants(
        self,
        variants: Sequence[genome.Variant],
        *,
        requested_scorers: Sequence[str],
        ontology_terms: Sequence[str] | None = None,
        progress_bar: bool = True,
        max_workers: int = 10,
    ) -> dict[str, anndata.AnnData]:
        self.looked_up.extend(variants)
        self.calls.append(
            _Call(
                max_workers,
                list(variants),
                list(requested_scorers),
                None if ontology_terms is None else list(ontology_terms),
            )
        )
        if max_workers == self.fail_workers:
            raise _service_error()
        if len(requested_scorers) == 1 and requested_scorers[0] in self.fail_scorers:
            raise _service_error()
        bad = [v for v in variants if not v.is_snv or v.reference_bases != _ref_base(v.position)]
        if bad and self.fail_lookups:
            key = os.environ.get("ALPHAGENOME_API_KEY", "")
            raise ValueError(
                f"not found: {bad[0]} (key {key}, x-goog-api-key: {'q' * 30}, "
                "cache C:\\Users\\someone\\atlas.db, /home/someone/atlas.db)"
            )
        self._check_size(1, requested_scorers, ontology_terms)
        return self._scores(list(variants), requested_scorers, ontology_terms)

    def _var(self, name: str, ontology_terms: Sequence[str] | None = None) -> pd.DataFrame:
        n_tracks = self.tracks[name]
        var = pd.DataFrame(
            {"name": [f"track{i}" for i in range(n_tracks)], "strand": ["."] * n_tracks},
            index=pd.Index([str(i) for i in range(n_tracks)]),
        )
        if name in NO_ONTOLOGY or name not in TRACKS:
            return var
        # CL:0000084 is in every ontology table; UBERON:0002048 fills more rows of fewer tables.
        other = "UBERON:0002048" if name.startswith(("ATAC", "CAGE")) else None
        var["ontology_curie"] = ["CL:0000084"] + [other] * (n_tracks - 1)
        if ontology_terms is not None:
            var = var.loc[var["ontology_curie"].isin(ontology_terms).to_numpy(), :]
        return var

    def _check_size(
        self,
        n_variants: int,
        requested_scorers: Sequence[str],
        ontology_terms: Sequence[str] | None,
    ) -> None:
        # No scorer filter means every scorer.
        names = list(requested_scorers) or list(self.tracks)
        n_tracks = sum(len(self._var(name, ontology_terms)) for name in names)
        size = int(n_variants * n_tracks * BYTES_PER_TRACK)
        if size > LIMIT:
            raise RuntimeError(f"CLIENT: Received message larger than max ({size} vs. {LIMIT})")

    def _scores(
        self,
        variants: list[genome.Variant],
        requested_scorers: Sequence[str],
        ontology_terms: Sequence[str] | None,
    ) -> dict[str, anndata.AnnData]:
        rng = np.random.default_rng(0)
        out: dict[str, anndata.AnnData] = {}
        for name in list(requested_scorers) or list(self.tracks):
            var = self._var(name, ontology_terms)
            genes = 2 if name in GENE_SCORERS else 1
            rows = [v for v in variants for _ in range(genes)]
            shape = (len(rows), len(var))
            x = rng.normal(size=shape).astype(np.float32)
            layers = None
            if name not in NO_QUANTILES:
                quantiles = rng.uniform(-1, 1, size=shape).astype(np.float32)
                quantiles[:1, :1] = np.nan
                layers = {"quantiles": quantiles}
            obs = pd.DataFrame(
                {"variant": rows}, index=pd.Index([str(i) for i in range(len(rows))])
            )
            out[name] = anndata.AnnData(X=x, obs=obs, var=var, layers=layers)
        return out


def _sweep_calls(client: FakeAtlasClient, n_runs: int) -> list[_Call]:
    """The throughput runs and the cache check, which follow the per-scorer calls."""
    start = len(client.tracks)
    return client.calls[start : start + n_runs + 1]


def _all_scorer_bytes() -> int:
    """float32 raw and quantile bytes of one variant over every scorer."""
    return 4 * sum(
        k * (2 if n in GENE_SCORERS else 1) * (1 if n in NO_QUANTILES else 2)
        for n, k in TRACKS.items()
    )


@pytest.fixture
def fake_atlas_client() -> FakeAtlasClient:
    return FakeAtlasClient()


@pytest.fixture
def fake_atlas_client_with_scorer() -> Callable[[str], FakeAtlasClient]:
    return lambda name: FakeAtlasClient(extra_scorer=name)


def test_report_has_no_scores_and_no_key(
    fake_atlas_client: FakeAtlasClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ALPHAGENOME_API_KEY", FAKE_KEY)
    rep = build_report(fake_atlas_client, workers=(1, 2), n_variants=4)
    text = json.dumps(rep)
    assert "FAKE-KEY-9d1c" not in text
    assert {"scorers", "avi_scorer", "throughput", "indel_error"} <= rep.keys()
    assert all(
        set(s) >= {"name", "n_tracks", "has_quantiles", "quantile_min", "quantile_max"}
        for s in rep["scorers"]
    )
    assert not any(isinstance(v, list) and len(v) > 64 for s in rep["scorers"] for v in s.values())


def test_avi_detection_is_case_insensitive(
    fake_atlas_client_with_scorer: Callable[[str], FakeAtlasClient],
) -> None:
    client = fake_atlas_client_with_scorer("Avi_Phred")
    assert build_report(client, workers=(1,), n_variants=2)["avi_scorer"] == "Avi_Phred"


def test_report_values(fake_atlas_client: FakeAtlasClient) -> None:
    rep = build_report(fake_atlas_client, workers=(1, 2), n_variants=4)
    assert rep["avi_scorer"] == "AVI_SCORE"
    assert rep["package_version"]
    scorers = {s["name"]: s for s in rep["scorers"]}
    assert scorers["ATAC"]["is_signed"] is True
    assert scorers["ATAC"]["n_tracks"] == 167
    assert scorers["ATAC"]["var_columns"] == ["name", "strand", "ontology_curie"]
    assert -1 <= scorers["ATAC"]["quantile_min"] < scorers["ATAC"]["quantile_max"] <= 1
    assert scorers["ATAC"]["raw_min"] < scorers["ATAC"]["raw_max"]
    assert scorers["ATAC"]["obs_per_variant"] == 1
    assert scorers["RNA_SEQ"]["obs_per_variant"] == 2
    assert scorers["CONTACT_MAPS"]["has_quantiles"] is False
    assert scorers["CONTACT_MAPS"]["quantile_min"] is None
    assert scorers["CONTACT_MAPS"]["quantile_max"] is None
    assert [t["max_workers"] for t in rep["throughput"]] == [1, 2]
    assert all(t["variants"] == 4 and t["variants_per_s"] > 0 for t in rep["throughput"])
    assert [c.max_workers for c in _sweep_calls(fake_atlas_client, 2)] == [1, 2, 1]
    assert rep["interval_query"]["n_variants"] == 96
    assert rep["bytes_per_variant"] == _all_scorer_bytes()
    assert scorers["ATAC"]["bytes_per_variant"] == 4 * 167 * 2
    json.dumps(rep, allow_nan=False)


def test_failing_lookups_are_recorded_without_secrets(
    fake_atlas_client: FakeAtlasClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ALPHAGENOME_API_KEY", FAKE_KEY)
    rep = build_report(fake_atlas_client, workers=(1,), n_variants=2)
    for field in ("indel_error", "missing_variant_error"):
        assert rep[field]["error_type"] == "ValueError"
        assert "not found: chr1:" in rep[field]["error_message"]
        for secret in (FAKE_KEY, "q" * 30, "someone"):
            assert secret not in rep[field]["error_message"]
    wrong_ref, deletion = fake_atlas_client.looked_up[-2:]
    assert len(deletion.reference_bases) == 2
    assert deletion.alternate_bases == deletion.reference_bases[0]
    assert deletion.reference_bases == "".join(_ref_base(deletion.position + i) for i in range(2))
    assert wrong_ref.is_snv
    assert wrong_ref.reference_bases != _ref_base(wrong_ref.position)
    assert wrong_ref.alternate_bases != wrong_ref.reference_bases


def test_lookup_that_does_not_raise_is_reported() -> None:
    rep = build_report(FakeAtlasClient(fail_lookups=False), workers=(1,), n_variants=2)
    assert rep["indel_error"]["error_type"] is None
    assert "no exception" in rep["indel_error"]["error_message"]


def test_failed_throughput_run_keeps_the_report(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ALPHAGENOME_API_KEY", FAKE_KEY)
    rep = build_report(FakeAtlasClient(fail_workers=2), workers=(1, 2, 4), n_variants=4)
    first, failed, last = rep["throughput"]
    assert failed["max_workers"] == 2
    assert failed["variants"] == 4
    assert failed["seconds"] is None
    assert failed["variants_per_s"] is None
    assert failed["error_type"] == "TimeoutError"
    assert FAKE_KEY not in failed["error_message"]
    for run in (first, last):
        assert run["seconds"] > 0
        assert "error_type" not in run
    assert rep["indel_error"]["error_type"] == "ValueError"
    assert rep["scorers"]


def test_each_run_gets_fresh_variants_and_cache_is_checked(
    fake_atlas_client: FakeAtlasClient,
) -> None:
    rep = build_report(fake_atlas_client, workers=(1, 5, 10, 20), n_variants=50)
    *runs, repeat = _sweep_calls(fake_atlas_client, 4)
    assert [c.max_workers for c in runs] == [1, 5, 10, 20]
    asked = [str(v) for c in runs for v in c.variants]
    assert len(asked) == len(set(asked)) == 200
    assert repeat.max_workers == 1
    assert repeat.variants == runs[0].variants
    check = rep["cache_check"]
    assert check["max_workers"] == 1
    assert check["variants"] == 50
    assert check["seconds_first"] == rep["throughput"][0]["seconds"]
    assert check["seconds_repeat"] > 0
    assert rep["n_variants_per_run"] == 50
    # 3 + 200 + 2 x 20 variants need three adjacent 32 bp intervals of 96 SNVs.
    starts = [i.start for i in fake_atlas_client.intervals]
    assert [i.width for i in fake_atlas_client.intervals] == [32, 32, 32]
    assert starts == [starts[0], starts[0] + 32, starts[0] + 64]
    assert [q["n_variants"] for q in rep["interval_queries"]] == [96, 96, 96]
    assert rep["interval_query"] == rep["interval_queries"][0]


def test_failed_interval_shrinks_every_slice() -> None:
    client = FakeAtlasClient(fail_intervals=[1])
    rep = build_report(client, workers=(1, 5, 10, 20), n_variants=50)
    # 192 found, 3 for the scorer sample, 2 x 20 for the profile runs, 149 // 4 left.
    assert rep["n_variants_per_run"] == 37
    assert [run["variants"] for run in rep["throughput"]] == [37] * 4
    asked = [str(v) for c in _sweep_calls(client, 4)[:4] for v in c.variants]
    assert len(asked) == len(set(asked)) == 148
    assert rep["interval_queries"][1]["error_type"] == "TimeoutError"
    assert rep["interval_queries"][1]["seconds"] is None
    assert rep["bytes_per_variant"] == _all_scorer_bytes()


def test_report_survives_when_every_interval_fails() -> None:
    client = FakeAtlasClient(fail_intervals=[0, 1, 2])
    rep = build_report(client, workers=(1, 2), n_variants=4)
    assert client.calls == []
    assert rep["interval_query"]["error_type"] == "TimeoutError"
    assert rep["n_variants_per_run"] == 0
    assert all(run["seconds"] is None and run["error_type"] for run in rep["throughput"])
    assert rep["cache_check"]["seconds_repeat"] is None
    assert rep["indel_error"]["error_type"] == "RuntimeError"
    assert rep["missing_variant_error"]["error_type"] == "RuntimeError"
    assert "every interval query failed" in rep["indel_error"]["error_message"]
    assert [a["error_type"] for a in rep["light_scorer_attempts"]] == ["TimeoutError"] * 3
    assert rep["bytes_per_variant"] is None
    json.dumps(rep, allow_nan=False)


def test_report_survives_failed_scorer_metadata() -> None:
    rep = build_report(FakeAtlasClient(fail_metadata=True), workers=(1,), n_variants=2)
    assert rep["scorers"]["error_type"] == "TimeoutError"
    assert rep["avi_scorer"] is None
    json.dumps(rep, allow_nan=False)


@pytest.mark.parametrize(
    ("failure", "code"),
    [({"fail_workers": 3}, 0), ({"fail_intervals": [0, 1, 2]}, 3)],
)
def test_main_exit_code_follows_throughput(
    failure: dict[str, Any],
    code: int,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from alphagenome.atlas import atlas

    def create(api_key: str, **_: object) -> FakeAtlasClient:
        return FakeAtlasClient(**failure)

    monkeypatch.setattr(atlas, "create", create)
    monkeypatch.setenv("ALPHAGENOME_API_KEY", FAKE_KEY)
    out = tmp_path / "probe.json"
    assert main(["--out", str(out), "--workers", "1", "3", "--n-variants", "5"]) == code
    assert FAKE_KEY not in out.read_text(encoding="utf-8")


def test_path_after_a_key_label_is_removed_whole() -> None:
    sanitized = probe._sanitize("API key: C:\\Users\\Jane Doe\\x")
    for part in ("Users", "Jane", "Doe", "\\x"):
        assert part not in sanitized


def _recording_create(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Patch the client factory and return the list that records each call."""
    from alphagenome.atlas import atlas

    calls: list[str] = []

    def create(api_key: str, **_: object) -> FakeAtlasClient:
        calls.append(api_key)
        raise PermissionError("refused")

    monkeypatch.setattr(atlas, "create", create)
    monkeypatch.setenv("ALPHAGENOME_API_KEY", FAKE_KEY)
    return calls


def test_directory_out_is_a_usage_error_before_any_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    calls = _recording_create(monkeypatch)
    with pytest.raises(SystemExit) as stopped:
        main(["--out", str(tmp_path)])
    assert stopped.value.code == 2
    assert calls == []
    assert "directory" in capsys.readouterr().err


def test_unwritable_out_stops_before_any_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    calls = _recording_create(monkeypatch)
    blocker = tmp_path / "file"
    blocker.write_text("x", encoding="utf-8")
    assert main(["--out", str(blocker / "probe.json")]) == 1
    assert calls == []
    err = capsys.readouterr().err
    assert "--out" in err
    assert FAKE_KEY not in err
    assert str(tmp_path) not in err


def test_write_check_leaves_the_out_path_as_it_was(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _recording_create(monkeypatch)
    old = tmp_path / "old.json"
    old.write_text("earlier report", encoding="utf-8")
    new = tmp_path / "new.json"
    assert main(["--out", str(old)]) == 1
    assert main(["--out", str(new)]) == 1
    assert len(calls) == 2
    assert old.read_text(encoding="utf-8") == "earlier report"
    assert not new.exists()


def test_fake_reproduces_the_oversized_interval_query() -> None:
    client = FakeAtlasClient()
    interval = genome.Interval("chr1", 1_000_000, 1_000_032)
    with pytest.raises(RuntimeError, match="larger than max"):
        client.query_interval(interval, requested_scorers=list(TRACKS))
    client.query_interval(interval, requested_scorers=["AVI_SCORE"])


def test_full_probe_stays_under_the_message_limit(fake_atlas_client: FakeAtlasClient) -> None:
    rep = build_report(fake_atlas_client, workers=(1, 5, 10, 20), n_variants=50)
    assert "larger than max" not in json.dumps(rep)
    assert rep["message_limit_bytes"] == LIMIT
    assert rep["light_scorer"] == "AVI_SCORE"
    assert fake_atlas_client.interval_scorers == [["AVI_SCORE"]] * 3
    assert all(q["scorer"] == "AVI_SCORE" for q in rep["interval_queries"])

    # Every scorer is described on its own, on the same three variants.
    assert [s["name"] for s in rep["scorers"]] == list(TRACKS)
    assert not any("error_type" in s for s in rep["scorers"])
    assert all(s["obs_per_variant"] >= 1 and s["bytes_per_variant"] > 0 for s in rep["scorers"])
    described = fake_atlas_client.calls[: len(TRACKS)]
    assert [c.scorers for c in described] == [[name] for name in TRACKS]
    assert rep["n_scorer_sample"] == 3
    assert all(c.variants == described[0].variants for c in described)

    for run in [*rep["throughput"], rep["cache_check"]]:
        assert run["profile"] == "avi"
        assert run["scorers"] == ["AVI_SCORE"]
    assert all(run["seconds"] > 0 for run in rep["throughput"])
    assert rep["cache_check"]["seconds_repeat"] > 0

    every, context = rep["profile_runs"]
    assert (every["profile"], context["profile"]) == ("all", "context")
    assert every["scorers"] == list(TRACKS)
    assert every["ontology_curie"] is None
    assert every["tracks_returned"] == sum(TRACKS.values())
    assert every["bytes_per_variant"] == rep["bytes_per_variant"] == _all_scorer_bytes()
    ontology_scorers = [name for name in TRACKS if name not in NO_ONTOLOGY]
    assert context["scorers"] == ontology_scorers
    assert context["ontology_curie"] == "CL:0000084"
    assert context["tracks_returned"] == len(ontology_scorers)
    assert context["bytes_per_variant"] < every["bytes_per_variant"]
    for run in (every, context):
        assert run["max_workers"] == 10
        assert run["variants"] == 20
        assert run["seconds"] > 0 and run["variants_per_s"] > 0
    context_call = next(c for c in fake_atlas_client.calls if c.ontology_terms)
    assert context_call.ontology_terms == ["CL:0000084"]

    # No variant is looked up by two of the sample, sweep and profile runs.
    sweep = _sweep_calls(fake_atlas_client, 4)[:4]
    profiles = fake_atlas_client.calls[len(TRACKS) + 5 : len(TRACKS) + 7]
    assert [c.scorers for c in profiles] == [list(TRACKS), ontology_scorers]
    asked = [str(v) for c in (described[0], *sweep, *profiles) for v in c.variants]
    assert len(asked) == len(set(asked)) == 3 + 200 + 40


def test_without_avi_the_smallest_scorer_is_used() -> None:
    client = FakeAtlasClient()
    client.tracks = {n: k for n, k in TRACKS.items() if not n.startswith("AVI")}
    rep = build_report(client, workers=(1,), n_variants=2)
    assert rep["avi_scorer"] is None
    assert rep["light_scorer"] == "SPLICE_SITES"
    assert client.interval_scorers == [["SPLICE_SITES"]]
    assert rep["throughput"][0]["scorers"] == ["SPLICE_SITES"]
    assert rep["throughput"][0]["seconds"] > 0


def test_one_failing_scorer_does_not_stop_the_others() -> None:
    rep = build_report(FakeAtlasClient(fail_scorers=["CAGE"]), workers=(1,), n_variants=2)
    scorers = {s["name"]: s for s in rep["scorers"]}
    assert scorers["CAGE"]["error_type"] == "TimeoutError"
    assert scorers["CAGE"]["has_quantiles"] is None
    assert scorers["CAGE"]["n_tracks"] == 546
    assert [n for n, s in scorers.items() if "error_type" in s] == ["CAGE"]
    assert rep["throughput"][0]["seconds"] > 0


def test_progress_lines_name_steps_without_secrets(
    fake_atlas_client: FakeAtlasClient,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("ALPHAGENOME_API_KEY", FAKE_KEY)
    build_report(fake_atlas_client, workers=(1, 2), n_variants=4)
    printed = capsys.readouterr()
    assert printed.out == ""
    lines = printed.err.splitlines()
    assert len(lines) >= 1 + 1 + len(TRACKS) + 2 + 1 + 2 + 1
    assert all(line.startswith("probe: ") and len(line) < 100 for line in lines)
    assert FAKE_KEY not in printed.err
    assert "chr1" not in printed.err


def _patch_create(monkeypatch: pytest.MonkeyPatch, client: FakeAtlasClient) -> None:
    from alphagenome.atlas import atlas

    def create(api_key: str, **_: object) -> FakeAtlasClient:
        return client

    monkeypatch.setattr(atlas, "create", create)
    monkeypatch.setenv("ALPHAGENOME_API_KEY", FAKE_KEY)


def test_next_light_scorer_is_used_when_the_first_returns_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = FakeAtlasClient(empty_scorers=["AVI_SCORE"])
    _patch_create(monkeypatch, client)
    out = tmp_path / "probe.json"
    assert main(["--out", str(out), "--workers", "1", "2", "--n-variants", "4"]) == 0
    rep = json.loads(out.read_text(encoding="utf-8"))
    assert rep["light_scorer_attempts"] == [
        {"scorer": "AVI_SCORE", "intervals_tried": 1, "n_variants": 0},
        {"scorer": "SPLICE_SITES", "intervals_tried": 1, "n_variants": 96},
    ]
    assert rep["light_scorer"] == "SPLICE_SITES"
    assert rep["avi_scorer"] == "AVI_SCORE"
    assert rep["interval_query"]["scorer"] == "SPLICE_SITES"
    assert [q["scorer"] for q in rep["interval_queries"]] == ["SPLICE_SITES"]
    assert all(run["seconds"] > 0 for run in rep["throughput"])
    assert all(run["scorers"] == ["SPLICE_SITES"] for run in rep["throughput"])
    assert rep["indel_error"]["error_type"] == "ValueError"


def test_three_attempts_then_exit_3_when_no_scorer_returns_variants(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = FakeAtlasClient(empty_scorers=list(TRACKS))
    _patch_create(monkeypatch, client)
    out = tmp_path / "probe.json"
    assert main(["--out", str(out), "--workers", "1", "--n-variants", "2"]) == 3
    rep = json.loads(out.read_text(encoding="utf-8"))
    tried = ["AVI_SCORE", "SPLICE_SITES", "PROCAP_ACTIVE"]
    assert [a["scorer"] for a in rep["light_scorer_attempts"]] == tried
    assert all(a["n_variants"] == 0 for a in rep["light_scorer_attempts"])
    assert rep["light_scorer"] == "AVI_SCORE"
    assert rep["interval_query"]["scorer"] == "PROCAP_ACTIVE"
    for field in ("indel_error", "missing_variant_error"):
        assert "returned no variants" in rep[field]["error_message"]
        assert "failed" not in rep[field]["error_message"]


def test_fallback_skips_scorers_too_large_for_one_interval() -> None:
    client = FakeAtlasClient(empty_scorers=list(TRACKS))
    # 2 x 96 variants x 72 bytes per track fits 4 MB up to 303 tracks.
    client.tracks = {n: TRACKS[n] for n in ("AVI_SCORE", "CHIP_TF", "SPLICE_SITE_USAGE", "ATAC")}
    rep = build_report(client, workers=(1,), n_variants=2)
    assert [a["scorer"] for a in rep["light_scorer_attempts"]] == ["AVI_SCORE", "ATAC"]


def test_metadata_request_is_timed_alone(fake_atlas_client: FakeAtlasClient) -> None:
    rep = build_report(fake_atlas_client, workers=(1,), n_variants=2)
    assert rep["metadata_seconds"] >= 0
    assert rep["metadata_seconds_error"] is None


def test_failed_metadata_timing_is_recorded() -> None:
    rep = build_report(FakeAtlasClient(fail_metadata=True), workers=(1,), n_variants=2)
    assert rep["metadata_seconds"] is None
    assert rep["metadata_seconds_error"]["error_type"] == "TimeoutError"


def test_importing_the_script_does_not_import_alphagenome() -> None:
    code = (
        "import importlib.util, sys\n"
        f"spec = importlib.util.spec_from_file_location('p', {str(SCRIPT)!r})\n"
        "spec.loader.exec_module(importlib.util.module_from_spec(spec))\n"
        "assert 'alphagenome' not in sys.modules\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_main_without_key_fails_and_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("ALPHAGENOME_API_KEY", raising=False)
    monkeypatch.setenv("UNRELATED_SETTING", "do-not-echo")
    out = tmp_path / "probe.json"
    assert main(["--out", str(out)]) == 1
    printed = capsys.readouterr()
    assert "ALPHAGENOME_API_KEY" in printed.err
    assert "do-not-echo" not in printed.out + printed.err
    assert not out.exists()


def test_main_writes_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from alphagenome.atlas import atlas

    keys: list[str] = []

    def create(api_key: str, **_: object) -> FakeAtlasClient:
        keys.append(api_key)
        return FakeAtlasClient()

    monkeypatch.setattr(atlas, "create", create)
    monkeypatch.setenv("ALPHAGENOME_API_KEY", FAKE_KEY)
    out = tmp_path / "new dir" / "probe.json"
    assert main(["--out", str(out), "--workers", "1", "3", "--n-variants", "5"]) == 0
    assert keys == [FAKE_KEY]
    text = out.read_text(encoding="utf-8")
    assert [t["max_workers"] for t in json.loads(text)["throughput"]] == [1, 3]
    printed = capsys.readouterr()
    assert FAKE_KEY not in text + printed.out + printed.err
    assert (printed.out + printed.err).isascii()


def test_main_reports_service_failure_without_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from alphagenome.atlas import atlas

    def create(api_key: str, **_: object) -> FakeAtlasClient:
        raise PermissionError(f"bad key {api_key}")

    monkeypatch.setattr(atlas, "create", create)
    monkeypatch.setenv("ALPHAGENOME_API_KEY", FAKE_KEY)
    out = tmp_path / "probe.json"
    assert main(["--out", str(out)]) == 1
    err = capsys.readouterr().err
    assert "PermissionError" in err
    assert FAKE_KEY not in err
    assert not out.exists()
