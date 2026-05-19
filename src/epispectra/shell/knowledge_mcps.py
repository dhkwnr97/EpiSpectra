"""Knowledge-MCP configuration loader (PubMed / KEGG / STRING / Reactome).

Per `docs/v2_05 §3.3`: knowledge MCPs are JSON-registry-configurable; the
agent in `shell/agent.py` attaches them as auxiliary toolsets. The registry
file `configs/mcp_servers.json` is the single source of truth.

This module reads the registry, validates the shape, and returns it as a
plain `dict`. It does NOT auto-install the MCP packages — `uvx pubmed-mcp`
etc. happens at runtime via the agent's PydanticAI configuration.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class KnowledgeMCPSpec:
    """One entry in the knowledge-MCP registry."""

    name: str
    command: str
    args: tuple[str, ...]
    description: str = ""
    optional: bool = True


def load_knowledge_mcps(
    config_path: Path = Path("configs/mcp_servers.json"),
) -> dict[str, KnowledgeMCPSpec]:
    """Read `configs/mcp_servers.json` → {name: KnowledgeMCPSpec}.

    Returns an empty dict if the file is missing (knowledge MCPs are optional).
    Raises `ValueError` if the file is present but malformed.
    """
    if not config_path.exists():
        return {}
    try:
        raw = json.loads(config_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"knowledge-MCP registry at {config_path} is not valid JSON: {exc}"
        ) from exc

    if "mcp_servers" not in raw:
        raise ValueError(
            f"knowledge-MCP registry at {config_path} missing 'mcp_servers' object"
        )
    servers = raw["mcp_servers"]
    if not isinstance(servers, dict):
        raise ValueError(
            f"knowledge-MCP registry at {config_path} missing 'mcp_servers' object"
        )

    out: dict[str, KnowledgeMCPSpec] = {}
    for name, payload in servers.items():
        if not isinstance(payload, dict):
            continue
        command = payload.get("command")
        args = payload.get("args", [])
        if not isinstance(command, str):
            continue
        out[name] = KnowledgeMCPSpec(
            name=name,
            command=command,
            args=tuple(args),
            description=str(payload.get("description", "")),
            optional=bool(payload.get("optional", True)),
        )
    return out
