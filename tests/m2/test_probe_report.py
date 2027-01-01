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


class FakeAtlasClient:
    """Answers the three AtlasClient calls the probe makes, with seeded numbers."""

    # name -> (is_signed, n_tracks, genes per variant (0: not gene-level), has quantiles)
    def __init__(self, extra_scorer: str | None = None, fail_lookups: bool = True) -> None:
        self.scorers: dict[str, tuple[bool, int, int, bool]] = {
            "ATAC": (True, 5, 0, True),
            "RNA_SEQ": (True, 3, 2, True),
            "CONTACT_MAPS": (False, 2, 0, False),
        }
        if extra_scorer is not None:
            self.scorers[extra_scorer] = (False, 1, 0, True)
        self.fail_lookups = fail_lookups
        self.workers_seen: list[int] = []
        self.looked_up: list[genome.Variant] = []

    def scorer_metadata(self) -> dict[str, _ScorerMetadata]:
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
        bad = [v for v in variants if not v.is_snv or v.reference_bases != _ref_base(v.position)]
        if bad and self.fail_lookups:
            key = os.environ.get("ALPHAGENOME_API_KEY", "")
            raise ValueError(
                f"not found: {bad[0]} (key {key}, x-goog-api-key: {'q' * 30}, "
                "cache C:\\Users\\someone\\atlas.db, /home/someone/atlas.db)"
            )
        if not bad:
            self.workers_seen.append(max_workers)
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
    assert fake_atlas_client.workers_seen == [1, 2]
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
        assert rep[field]["type"] == "ValueError"
        assert "not found: chr1:" in rep[field]["message"]
        for secret in (FAKE_KEY, "q" * 30, "someone"):
            assert secret not in rep[field]["message"]
    wrong_ref, deletion = fake_atlas_client.looked_up[-2:]
    assert len(deletion.reference_bases) == 2
    assert deletion.alternate_bases == deletion.reference_bases[0]
    assert deletion.reference_bases == "".join(_ref_base(deletion.position + i) for i in range(2))
    assert wrong_ref.is_snv
    assert wrong_ref.reference_bases != _ref_base(wrong_ref.position)
    assert wrong_ref.alternate_bases != wrong_ref.reference_bases


def test_lookup_that_does_not_raise_is_reported() -> None:
    rep = build_report(FakeAtlasClient(fail_lookups=False), workers=(1,), n_variants=2)
    assert rep["indel_error"]["type"] is None
    assert "no exception" in rep["indel_error"]["message"]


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
    assert main(["--out", str(out)]) != 0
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
