"""`EpiSpectra()` facade smoke tests, kept consistent across phases.

M5 update: `cache_status()` now works without artifacts (it inspects file
presence). `score`/`score_batch` raise `ArtifactsNotFoundError` rather than
`NotImplementedError`. `find_credible_set` still raises `NotImplementedError`
(M2 SuSiE-RSS bridge requires R + per-locus (z, R), out of scope for M5).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from epispectra import EpiSpectra
from epispectra.facade import ArtifactsNotFoundError
from epispectra.shell.schemas import CacheStatus


def test_facade_instantiation_no_raw_data(tmp_data_root: Path) -> None:
    es = EpiSpectra(data_root=tmp_data_root)
    assert es.data_root == tmp_data_root
    assert es.model_version.startswith("alphagenome-")


def test_facade_uses_env_var_for_api_key(
    monkeypatch: pytest.MonkeyPatch, tmp_data_root: Path
) -> None:
    monkeypatch.setenv("ALPHAGENOME_API_KEY", "test-key-abc")
    es = EpiSpectra(data_root=tmp_data_root)
    assert es.alphagenome_api_key == "test-key-abc"


def test_facade_explicit_api_key_overrides_env(
    monkeypatch: pytest.MonkeyPatch, tmp_data_root: Path
) -> None:
    monkeypatch.setenv("ALPHAGENOME_API_KEY", "env-key")
    es = EpiSpectra(data_root=tmp_data_root, alphagenome_api_key="explicit-key")
    assert es.alphagenome_api_key == "explicit-key"


def test_validate_data_returns_report_shape(tmp_data_root: Path) -> None:
    es = EpiSpectra(data_root=tmp_data_root)
    report = es.validate_data()
    assert set(report.keys()) == {"present", "missing", "remediation"}
    assert isinstance(report["present"], list)
    assert isinstance(report["missing"], list)
    assert isinstance(report["remediation"], list)


def test_validate_data_reports_m1_required_files(tmp_data_root: Path) -> None:
    """M1 populates `REQUIRED_FILES` with the Week-1 starter set per
    `docs/v2_03 §13`. On a fresh repo with no raw data placed, validate_data
    must report every required file as missing and emit one remediation per
    missing item."""
    es = EpiSpectra(data_root=tmp_data_root)
    report = es.validate_data()

    assert report["present"] == [], "no data placed; nothing should be present"
    assert len(report["missing"]) > 0, "M1 declares at least one required file"
    assert len(report["remediation"]) == len(report["missing"])

    # Spot-check that the ClinVar entry is in the report (most basic Week-1 file).
    assert any("clinvar.vcf.gz" in path for path in report["missing"]), (
        "ClinVar VCF must appear in the M1 required-file manifest"
    )


def test_cache_status_works_without_artifacts(tmp_data_root: Path) -> None:
    """M5: cache_status walks the filesystem and reports presence/absence."""
    es = EpiSpectra(data_root=tmp_data_root)
    status = es.cache_status()
    assert isinstance(status, CacheStatus)
    assert status.n_variants_cached == 0
    assert status.n_tissues_cached == 0
    # No artifacts on a fresh tmp_data_root
    assert all(v is False for v in status.artifacts_present.values())


def test_score_raises_artifacts_not_found_without_training(tmp_data_root: Path) -> None:
    """M5: score now goes through the artifact-loader, which raises
    `ArtifactsNotFoundError` (a FileNotFoundError subclass) when M3 has
    not been run yet."""
    es = EpiSpectra(data_root=tmp_data_root)
    with pytest.raises(ArtifactsNotFoundError) as exc_info:
        es.score("chr1_12345_A_G", tissue="cortex")
    msg = str(exc_info.value)
    assert "train_full_pipeline.py" in msg
    assert "lightgbm_final.txt" in msg or "standardizer.json" in msg


def test_score_batch_raises_artifacts_not_found_without_training(tmp_data_root: Path) -> None:
    es = EpiSpectra(data_root=tmp_data_root)
    with pytest.raises(ArtifactsNotFoundError):
        es.score_batch(["chr1_12345_A_G"], tissue="cortex")


def test_score_batch_empty_returns_empty(tmp_data_root: Path) -> None:
    """Edge case: empty `variants` returns `[]` without touching artifacts."""
    es = EpiSpectra(data_root=tmp_data_root)
    out = es.score_batch([], tissue="cortex")
    assert out == []


def test_find_credible_set_still_deferred(tmp_data_root: Path) -> None:
    """find_credible_set requires the R bridge + per-locus (z, R) extraction
    (M2). The MCP surface exposes it but the facade currently raises with a
    clear pointer per caveat M2.1."""
    es = EpiSpectra(data_root=tmp_data_root)
    with pytest.raises(NotImplementedError) as exc_info:
        es.find_credible_set("chr1:12000-13000", tissue="cortex")
    assert "SusieRssBridge" in str(exc_info.value)
