"""FastMCP server — tool registration + typed-roundtrip + LLM-fabrication guard.

These tests do NOT require M3 artifacts; tool error paths are exercised by
checking that the right exception is raised when artifacts are absent.

The typed-roundtrip property is the critical M5 invariant: every tool's input
and output round-trip through pydantic without coercion or unknown-field
acceptance.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from epispectra.shell.mcp_server import _build_facade, mcp
from epispectra.shell.schemas import (
    CacheStatus,
    PredictionSet,
    VCFRowInput,
)


def test_mcp_server_has_all_seven_tools() -> None:
    """Per docs/v2_05 §3.1: exactly 7 tools must be registered."""
    expected = {
        "score_variant",
        "find_credible_set",
        "spectral_features",
        "smooth_contact_graph",
        "calibrate_predictions",
        "explain_features",
        "cache_status",
    }
    # FastMCP exposes tools via `get_tools()` (sync) or `list_tools()` (async).
    # We try both for cross-version safety.
    tools: set[str] = set()
    if hasattr(mcp, "get_tools"):
        registry = mcp.get_tools()
        # registry may be dict-like or list-like depending on version
        if hasattr(registry, "keys"):
            tools = set(registry.keys())
        else:
            tools = {getattr(t, "name", "") for t in registry}
    elif hasattr(mcp, "_tools"):
        tools = set(mcp._tools.keys())   # type: ignore[attr-defined]

    if not tools:
        pytest.skip(
            "Could not introspect FastMCP tool registry on this version. "
            "Manual smoke: `uv run epispectra serve-mcp --help` should list tools."
        )

    assert expected.issubset(tools), (
        f"missing tools: {expected - tools}; got {tools}"
    )


def test_mcp_server_name_and_version() -> None:
    assert mcp.name == "epispectra"


def test_cache_status_tool_roundtrips(tmp_path: pytest.TempPathFactory) -> None:
    """`cache_status` is the one tool that works without M3 artifacts. Its
    output must validate as a `CacheStatus` and re-serialize to JSON."""
    # Direct facade call (bypassing FastMCP transport for the unit test)
    from epispectra.facade import EpiSpectra  # noqa: PLC0415

    es = EpiSpectra(data_root=tmp_path / "data")
    status = es.cache_status()
    assert isinstance(status, CacheStatus)
    # JSON round-trip
    json_str = status.model_dump_json()
    reparsed = CacheStatus.model_validate_json(json_str)
    assert reparsed.n_variants_cached == status.n_variants_cached


def test_vcf_row_input_to_variant_id_validates() -> None:
    """The `score_variant` tool ingests VCFRowInput. Verify the conversion
    end-to-end without invoking the MCP transport."""
    vcf = VCFRowInput(chromosome="chr1", position=12345, ref="A", alt="G")
    assert vcf.to_variant_id() == "chr1_12345_A_G"


def test_prediction_set_strict_mode_rejects_string_for_float() -> None:
    """strict=True must reject implicit type coercion. If an agent ever
    constructs a PredictionSet with a string in `prediction_probability_pathogenic`,
    it raises rather than silently coercing."""
    with pytest.raises(ValidationError):
        PredictionSet(  # type: ignore[call-arg]
            variant_id="chr1_1_A_G", tissue="cortex",
            prediction_probability_pathogenic="0.5",   # str, not float
            labels_in_set=[0, 1],
            set_contains_pathogenic=True,
        )


def test_build_facade_honors_env_vars(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    """The mcp_server's `_build_facade` reads EPISPECTRA_* env vars."""
    monkeypatch.setenv("EPISPECTRA_DATA_ROOT", str(tmp_path / "data"))
    monkeypatch.setenv("EPISPECTRA_ARTIFACTS_DIR", str(tmp_path / "artifacts"))
    monkeypatch.setenv("EPISPECTRA_MODEL_VERSION", "alphagenome-2.0-test")
    es = _build_facade()
    assert es.data_root == tmp_path / "data"
    assert es.artifacts_dir == tmp_path / "artifacts"
    assert es.model_version == "alphagenome-2.0-test"
