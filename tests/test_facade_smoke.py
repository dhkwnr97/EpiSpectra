"""`EpiSpectra()` instantiates with no raw data and `validate_data()` returns
the expected report shape. Other methods raise `NotImplementedError` with a
helpful message naming the phase that lands them.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from epispectra import EpiSpectra


def test_facade_instantiation_no_raw_data(tmp_data_root: Path) -> None:
    es = EpiSpectra(data_root=tmp_data_root)
    assert es.data_root == tmp_data_root
    assert es.model_version.startswith("alphagenome-")


def test_facade_uses_env_var_for_api_key(monkeypatch: pytest.MonkeyPatch, tmp_data_root: Path) -> None:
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


def test_validate_data_no_required_files_yet_in_m0(tmp_data_root: Path) -> None:
    """M0 ships an empty `REQUIRED_FILES`. M1 populates it; this test will be
    extended there to enumerate the Week-1 starter set."""
    es = EpiSpectra(data_root=tmp_data_root)
    report = es.validate_data()
    assert report["missing"] == []


@pytest.mark.parametrize(
    "method_name, args, phase_tag",
    [
        ("score", ("chr1_12345_A_G", "cortex"), "M3"),
        ("score_batch", (["chr1_12345_A_G"], "cortex"), "M3"),
        ("find_credible_set", ("chr1:12000-13000", "cortex"), "M2"),
        ("cache_status", (), "M1"),
    ],
)
def test_stub_methods_raise_with_phase_tag(
    tmp_data_root: Path,
    method_name: str,
    args: tuple[object, ...],
    phase_tag: str,
) -> None:
    es = EpiSpectra(data_root=tmp_data_root)
    method = getattr(es, method_name)
    with pytest.raises(NotImplementedError) as exc_info:
        method(*args)
    assert phase_tag in str(exc_info.value)
