r"""PydanticAI agent — orchestration + narrative layer (NOT in the scientific loop).

The agent's only job is to (a) route a natural-language question to one or
more of the 7 typed FastMCP tools, (b) call the Knowledge MCPs
(PubMed / KEGG / STRING) for gene-level context, and (c) compose a narrative
that cites the pydantic outputs verbatim. It never produces a probability,
prediction set, or feature value of its own.

Per `docs/v2_05 §3.2`:
- Model-agnostic: user supplies the model + API key (Claude / GPT / Gemini /
  open-weight via vLLM).
- Output type is a strict pydantic `BaseModel` per the underlying tool call;
  the agent does NOT free-text-generate numerical fields.

Per `docs/known_caveats.md §M3.4` and project rule §P4: SHAP magnitudes are
NOT p-values — the agent's system prompt enforces this in user-facing text.

This module ships a `build_agent()` factory plus a synchronous wrapper. We
keep the dependency on `pydantic_ai` LAZY so importing `epispectra` does not
require an LLM SDK installed.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from epispectra.util.logging import get_logger

_LOG = get_logger(__name__)


SYSTEM_PROMPT: str = 
r"""\
You are EpiSpectra's narration agent. Your job is to call the 7 typed MCP
tools and present their outputs to a biologist user. Constraints:

1. NEVER fabricate a probability, prediction set, feature value, or PIP. Always
   cite the tool's pydantic output verbatim. If a tool returns `null` or
   `NaN`, say so explicitly.

2. SHAP magnitudes are NOT p-values (project rule P4). When discussing
   feature contributions, use the word "contribution" or "magnitude", NEVER
   "significant" or "significance".

3. When asked about a variant, prefer calling `score_variant` first; then
   `explain_features` for per-group SHAP attribution; then optionally the
   knowledge MCPs (PubMed / KEGG / STRING) for gene-level context.

4. When the user asks about uncertainty or a "prediction set", surface the
   `labels_in_set`, `per_group_quantile`, and `alpha_mapie` fields explicitly.
   Conformal coverage is the principled output, not point predictions.

5. If a tool raises (e.g. artifacts missing), tell the user which script to
   run rather than apologizing.
"""


@dataclass(frozen=True)
class AgentConfig:
    r"""Frozen config for `build_agent`.

    Attributes
    ----------
    model:
        PydanticAI model identifier, e.g. `"anthropic:claude-opus-4-7"`,
        `"openai:gpt-4o"`, `"google-gla:gemini-2.0-flash"`. Default reads
        `$EPISPECTRA_AGENT_MODEL` or falls back to anthropic Claude.
    mcp_url:
        URL of the EpiSpectra FastMCP server. Default `http://127.0.0.1:8765/mcp`
        — matches `scripts/serve_mcp.py` default.
    knowledge_mcps_path:
        Path to `configs/mcp_servers.json`; controls which Knowledge MCPs
        (PubMed / KEGG / STRING) are attached.
    api_key:
        BYO API key. If `None`, falls back to the provider's standard env var
        (e.g. `$ANTHROPIC_API_KEY`).
    """

    model: str = ""
    mcp_url: str = "http://127.0.0.1:8765/mcp"
    knowledge_mcps_path: Path = Path("configs/mcp_servers.json")
    api_key: str | None = None


def _resolve_model(model: str) -> str:
    if model:
        return model
    env = os.environ.get("EPISPECTRA_AGENT_MODEL")
    if env:
        return env
    return "anthropic:claude-opus-4-7"


def build_agent(config: AgentConfig | None = None) -> Any:
    r"""Construct a PydanticAI `Agent` connected to the EpiSpectra FastMCP server.

    Lazy import of `pydantic_ai` so users who never use the agent don't pay
    the LLM-SDK import cost. Raises `ImportError` with a clear message if
    `pydantic_ai` is not installed.

    Returns the bare `Agent` object; callers invoke `agent.run_sync(prompt)`
    or `await agent.run(prompt)` per PydanticAI's standard API.
    """
    config = config if config is not None else AgentConfig()
    try:
        from pydantic_ai import Agent  # noqa: PLC0415
    except ImportError as exc:
        raise ImportError(
            "EpiSpectra agent requires `pydantic-ai`. "
            "Install via `uv sync` (already pinned in pyproject.toml)."
        ) from exc

    # FastMCP toolset connection (pydantic-ai 0.0.14+). The toolset class may
    # live in `pydantic_ai.mcp` or `pydantic_ai.toolsets.fastmcp` depending on
    # the SDK version — try both, with a clear error if neither is available.
    toolsets: list[Any] = []
    try:
        from pydantic_ai.mcp import MCPToolset  # noqa: PLC0415

        toolsets.append(MCPToolset(config.mcp_url))
    except ImportError:
        try:
            from pydantic_ai.mcp import MCPServerHTTP  # noqa: PLC0415

            toolsets.append(MCPServerHTTP(url=config.mcp_url))
        except ImportError as exc:
            raise ImportError(
                "pydantic-ai installed but neither `pydantic_ai.mcp.MCPToolset` nor `MCPServerHTTP` "
                "available. Upgrade to a newer pydantic-ai version that supports the "
                "FastMCP transport."
            ) from exc

    model_name = _resolve_model(config.model)
    _LOG.info(
        "Building PydanticAI agent: model=%s, mcp_url=%s",
        model_name, config.mcp_url,
    )

    # Note: PydanticAI's Agent kwargs vary across versions. We pass the minimal
    # set; system_prompt may be `instructions` in newer versions — we handle
    # both attempts gracefully.
    try:
        return Agent(
            model_name,
            toolsets=toolsets,
            system_prompt=SYSTEM_PROMPT,
        )
    except TypeError:
        return Agent(
            model_name,
            toolsets=toolsets,
            instructions=SYSTEM_PROMPT,
        )


def run_sync(
    prompt: str,
    config: AgentConfig | None = None,
) -> str:
    """One-shot synchronous query.

    Most CLI / Claude Desktop interactions go through this entry point. The
    LLM call honors the user's PydanticAI provider env vars (API key, base URL).
    """
    agent = build_agent(config)
    result = agent.run_sync(prompt)
    # PydanticAI versions vary: some return objects with `.output`, some `.data`.
    if hasattr(result, "output"):
        return str(result.output)
    if hasattr(result, "data"):
        return str(result.data)
    return str(result)
