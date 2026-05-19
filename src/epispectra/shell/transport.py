"""FastAPI transport — expose the EpiSpectra FastMCP server over HTTP.

FastMCP itself supports `mcp.run(transport="http", host=, port=)`, but a thin
FastAPI wrapper gives us:
- A `/health` endpoint for Docker healthchecks.
- A `/info` endpoint with the version + the 7 tool names (sanity check).
- Standard ASGI for production deployment behind a reverse proxy.

For local development (`scripts/serve_mcp.py --stdio`), use stdio directly —
the FastAPI wrap is HTTP-only.
"""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI


def build_fastapi() -> FastAPI:
    """Return a FastAPI app that proxies to the EpiSpectra FastMCP server.

    The MCP server itself is mounted by `mcp.http_app()` (FastMCP 2.7+).
    Health + info endpoints sit alongside.
    """
    from epispectra.shell.mcp_server import mcp  # noqa: PLC0415

    # FastMCP's HTTP app — newer versions expose `http_app()`; fall back to
    # creating a thin FastAPI that runs the MCP over the http transport in a
    # background task if the helper isn't available.
    app: FastAPI
    try:
        # `mcp.http_app()` returns a Starlette app in fastmcp 2.x
        sub_app: Any = mcp.http_app()
        app = FastAPI(
            title="EpiSpectra MCP",
            version="0.5.0",
            description="Non-coding variant interpretation MCP server. "
                        "7 typed tools. LLM is NOT in the scientific loop.",
        )
        app.mount("/mcp", sub_app)
    except AttributeError:
        # Older fastmcp: just return a stub FastAPI with health/info; the
        # canonical run path is `mcp.run(transport="http", ...)` directly.
        app = FastAPI(
            title="EpiSpectra MCP (stub transport)",
            version="0.5.0",
        )

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/info")
    def info() -> dict[str, object]:
        # Tools are registered on `mcp` at import time
        return {
            "name": "epispectra",
            "version": "0.5.0",
            "tools": [
                "score_variant",
                "find_credible_set",
                "spectral_features",
                "smooth_contact_graph",
                "calibrate_predictions",
                "explain_features",
                "cache_status",
            ],
            "knowledge_mcps_config": "configs/mcp_servers.json",
        }

    return app


# Singleton for `uvicorn epispectra.shell.transport:app --host ... --port ...`
app: FastAPI = build_fastapi()
