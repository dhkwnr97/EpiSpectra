"""FastAPI transport health/info endpoints + agent config + knowledge-MCP loader."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from epispectra.shell.agent import AgentConfig, _resolve_model
from epispectra.shell.knowledge_mcps import KnowledgeMCPSpec, load_knowledge_mcps
from epispectra.shell.transport import build_fastapi


@pytest.fixture
def client() -> TestClient:
    return TestClient(build_fastapi())


def test_health_endpoint(client: TestClient) -> None:
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_info_endpoint_lists_all_seven_tools(client: TestClient) -> None:
    r = client.get("/info")
    assert r.status_code == 200
    payload = r.json()
    assert payload["name"] == "epispectra"
    assert payload["version"] == "0.5.0"
    assert set(payload["tools"]) == {
        "score_variant",
        "find_credible_set",
        "spectral_features",
        "smooth_contact_graph",
        "calibrate_predictions",
        "explain_features",
        "cache_status",
    }


# ----- Agent config -----


def test_agent_config_default_mcp_url() -> None:
    cfg = AgentConfig()
    assert cfg.mcp_url.endswith("/mcp")


def test_resolve_model_default_when_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("EPISPECTRA_AGENT_MODEL", raising=False)
    assert _resolve_model("") == "anthropic:claude-opus-4-7"


def test_resolve_model_uses_env_var(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EPISPECTRA_AGENT_MODEL", "openai:gpt-4o-mini")
    assert _resolve_model("") == "openai:gpt-4o-mini"


def test_resolve_model_explicit_overrides_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EPISPECTRA_AGENT_MODEL", "openai:gpt-4o-mini")
    assert _resolve_model("google-gla:gemini-2.0-flash") == "google-gla:gemini-2.0-flash"


# ----- Knowledge MCPs -----


def test_load_knowledge_mcps_default_config() -> None:
    """The shipped configs/mcp_servers.json should list pubmed/kegg/string."""
    config_path = Path("configs/mcp_servers.json")
    if not config_path.exists():
        pytest.skip("configs/mcp_servers.json not in CWD; run from repo root")
    specs = load_knowledge_mcps(config_path)
    assert "pubmed" in specs
    assert "kegg" in specs
    assert "string" in specs
    for name, spec in specs.items():
        assert isinstance(spec, KnowledgeMCPSpec)
        assert spec.command  # non-empty
        assert isinstance(spec.args, tuple)


def test_load_knowledge_mcps_missing_returns_empty(tmp_path: Path) -> None:
    assert load_knowledge_mcps(tmp_path / "absent.json") == {}


def test_load_knowledge_mcps_malformed_raises(tmp_path: Path) -> None:
    p = tmp_path / "bad.json"
    p.write_text("not json at all", encoding="utf-8")
    with pytest.raises(ValueError, match="not valid JSON"):
        load_knowledge_mcps(p)


def test_load_knowledge_mcps_missing_servers_key_raises(tmp_path: Path) -> None:
    p = tmp_path / "wrong.json"
    p.write_text(json.dumps({"something_else": {}}), encoding="utf-8")
    with pytest.raises(ValueError, match="missing 'mcp_servers'"):
        load_knowledge_mcps(p)
