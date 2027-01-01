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


class FakeAtlasClient:
    """Answers the three AtlasClient calls the probe makes, with seeded numbers."""

    # name -> (is_signed, n_tracks, genes per variant (0: not gene-level), has quantiles)
    def __init__(
        self,
        extra_scorer: str | None = None,
        fail_lookups: bool = True,
        fail_workers: int | None = None,
        fail_intervals: Sequence[int] = (),
        fail_metadata: bool = False,
    ) -> None:
        self.scorers: dict[str, tuple[bool, int, int, bool]] = {
            "ATAC": (True, 5, 0, True),
            "RNA_SEQ": (True, 3, 2, True),
            "CONTACT_MAPS": (False, 2, 0, False),
        }
        if extra_scorer is not None:
            self.scorers[extra_scorer] = (False, 1, 0, True)
        self.fail_lookups = fail_lookups
        self.fail_workers = fail_workers
        self.fail_intervals = set(fail_intervals)
        self.fail_metadata = fail_metadata
        self.intervals: list[genome.Interval] = []
        # Every query_variants call, as (max_workers, variants).
        self.calls: list[tuple[int, list[genome.Variant]]] = []
        self.looked_up: list[genome.Variant] = []

    def scorer_metadata(self) -> dict[str, _ScorerMetadata]:
        if self.fail_metadata:
            raise _service_error()
        return {
            name: _ScorerMetadata(name, signed, self._var(n_tracks))
            for name, (signed, n_tracks, _, _) in self.scorers.items()
        }

    def query_interval(
        self,
        interval: genome.Interval,
        *,
        requested_scorers: Sequence[str],
        progress_bar: bool = True,
        max_workers: int = 10,
    ) -> dict[str, anndata.AnnData]:
        self.intervals.append(interval)
        if len(self.intervals) - 1 in self.fail_intervals:
            raise _service_error()
        variants = [
            genome.Variant(interval.chromosome, position, _ref_base(position), alt)
            for position in range(interval.start + 1, interval.end + 1)
            for alt in "ACGT"
            if alt != _ref_base(position)
        ]
        return self._scores(variants, requested_scorers)

    def query_variants(
        self,
        variants: Sequence[genome.Variant],
        *,
        requested_scorers: Sequence[str],
        progress_bar: bool = True,
        max_workers: int = 10,
    ) -> dict[str, anndata.AnnData]:
        self.looked_up.extend(variants)
        self.calls.append((max_workers, list(variants)))
        if max_workers == self.fail_workers:
            raise _service_error()
        bad = [v for v in variants if not v.is_snv or v.reference_bases != _ref_base(v.position)]
        if bad and self.fail_lookups:
            key = os.environ.get("ALPHAGENOME_API_KEY", "")
            raise ValueError(
                f"not found: {bad[0]} (key {key}, x-goog-api-key: {'q' * 30}, "
                "cache C:\\Users\\someone\\atlas.db, /home/someone/atlas.db)"
            )
        return self._scores(list(variants), requested_scorers)

    @staticmethod
    def _var(n_tracks: int) -> pd.DataFrame:
        return pd.DataFrame(
            {"name": [f"track{i}" for i in range(n_tracks)], "strand": ["."] * n_tracks},
            index=pd.Index([str(i) for i in range(n_tracks)]),
        )

    def _scores(
        self, variants: list[genome.Variant], requested_scorers: Sequence[str]
    ) -> dict[str, anndata.AnnData]:
        rng = np.random.default_rng(0)
        out: dict[str, anndata.AnnData] = {}
        for name in requested_scorers:
            _, n_tracks, n_genes, has_quantiles = self.scorers[name]
            rows = [v for v in variants for _ in range(max(n_genes, 1))]
            shape = (len(rows), n_tracks)
            x = rng.normal(size=shape).astype(np.float32)
            layers = None
            if has_quantiles:
                quantiles = rng.uniform(-1, 1, size=shape).astype(np.float32)
                quantiles[0, 0] = np.nan
                layers = {"quantiles": quantiles}
            obs = pd.DataFrame(
                {"variant": rows}, index=pd.Index([str(i) for i in range(len(rows))])
            )
            out[name] = anndata.AnnData(X=x, obs=obs, var=self._var(n_tracks), layers=layers)
        return out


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
    assert rep["avi_scorer"] is None
    assert rep["package_version"]
    scorers = {s["name"]: s for s in rep["scorers"]}
    assert scorers["ATAC"]["is_signed"] is True
    assert scorers["ATAC"]["n_tracks"] == 5
    assert scorers["ATAC"]["var_columns"] == ["name", "strand"]
    assert -1 <= scorers["ATAC"]["quantile_min"] < scorers["ATAC"]["quantile_max"] <= 1
    assert scorers["ATAC"]["raw_min"] < scorers["ATAC"]["raw_max"]
    assert scorers["ATAC"]["obs_per_variant"] == 1
    assert scorers["RNA_SEQ"]["obs_per_variant"] == 2
    assert scorers["CONTACT_MAPS"]["has_quantiles"] is False
    assert scorers["CONTACT_MAPS"]["quantile_min"] is None
    assert scorers["CONTACT_MAPS"]["quantile_max"] is None
    assert [t["max_workers"] for t in rep["throughput"]] == [1, 2]
    assert all(t["variants"] == 4 and t["variants_per_s"] > 0 for t in rep["throughput"])
    assert [workers for workers, _ in fake_atlas_client.calls[:3]] == [1, 2, 1]
    assert rep["interval_query"]["n_variants"] == 96
    # float32: ATAC 5 raw + 5 quantile, RNA_SEQ 2 genes x (3 + 3), CONTACT_MAPS 2 raw
    assert rep["bytes_per_variant"] == 4 * (10 + 12 + 2)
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
    runs = fake_atlas_client.calls[:4]
    assert [workers for workers, _ in runs] == [1, 5, 10, 20]
    asked = [str(v) for _, variants in runs for v in variants]
    assert len(asked) == len(set(asked)) == 200
    repeat_workers, repeated = fake_atlas_client.calls[4]
    assert repeat_workers == 1
    assert repeated == runs[0][1]
    check = rep["cache_check"]
    assert check["max_workers"] == 1
    assert check["variants"] == 50
    assert check["seconds_first"] == rep["throughput"][0]["seconds"]
    assert check["seconds_repeat"] > 0
    assert rep["n_variants_per_run"] == 50
    # 200 variants need three adjacent 32 bp intervals of 96 SNVs.
    starts = [i.start for i in fake_atlas_client.intervals]
    assert [i.width for i in fake_atlas_client.intervals] == [32, 32, 32]
    assert starts == [starts[0], starts[0] + 32, starts[0] + 64]
    assert [q["n_variants"] for q in rep["interval_queries"]] == [96, 96, 96]
    assert rep["interval_query"] == rep["interval_queries"][0]


def test_failed_interval_shrinks_every_slice() -> None:
    client = FakeAtlasClient(fail_intervals=[1])
    rep = build_report(client, workers=(1, 5, 10, 20), n_variants=50)
    assert rep["n_variants_per_run"] == 48
    assert [run["variants"] for run in rep["throughput"]] == [48] * 4
    asked = [str(v) for _, variants in client.calls[:4] for v in variants]
    assert len(asked) == len(set(asked)) == 192
    assert rep["interval_queries"][1]["error_type"] == "TimeoutError"
    assert rep["interval_queries"][1]["seconds"] is None
    assert rep["bytes_per_variant"] == 4 * (10 + 12 + 2)


def test_report_survives_when_every_interval_fails() -> None:
    client = FakeAtlasClient(fail_intervals=[0])
    rep = build_report(client, workers=(1, 2), n_variants=4)
    assert client.calls == []
    assert rep["interval_query"]["error_type"] == "TimeoutError"
    assert rep["n_variants_per_run"] == 0
    assert all(run["seconds"] is None and run["error_type"] for run in rep["throughput"])
    assert rep["cache_check"]["seconds_repeat"] is None
    assert rep["indel_error"]["error_type"] == "RuntimeError"
    assert rep["missing_variant_error"]["error_type"] == "RuntimeError"
    assert rep["bytes_per_variant"] is None
    json.dumps(rep, allow_nan=False)


def test_report_survives_failed_scorer_metadata() -> None:
    rep = build_report(FakeAtlasClient(fail_metadata=True), workers=(1,), n_variants=2)
    assert rep["scorers"]["error_type"] == "TimeoutError"
    assert rep["avi_scorer"] is None
    json.dumps(rep, allow_nan=False)


@pytest.mark.parametrize(
    ("failure", "code"),
    [({"fail_workers": 3}, 0), ({"fail_intervals": [0]}, 3)],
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
