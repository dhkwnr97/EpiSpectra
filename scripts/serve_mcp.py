"""Run the EpiSpectra FastMCP server (stdio or HTTP).

Run:
    # stdio — for Claude Desktop integration (`mcpServers` config)
    uv run python scripts/serve_mcp.py --stdio

    # HTTP — for Docker / remote clients
    uv run python scripts/serve_mcp.py --host 0.0.0.0 --port 8765

Or via the project's CLI entry-point:
    uv run epispectra serve-mcp --host 127.0.0.1 --port 8765
"""

from __future__ import annotations

import typer

from epispectra.shell.mcp_server import main_http, main_stdio
from epispectra.util.logging import get_logger

_LOG = get_logger("serve_mcp")
app = typer.Typer(no_args_is_help=False)


@app.command()
def serve(
    stdio: bool = typer.Option(False, "--stdio", help="Use stdio transport."),
    host: str = typer.Option("127.0.0.1", "--host"),
    port: int = typer.Option(8765, "--port"),
) -> None:
    """Run the MCP server."""
    if stdio:
        main_stdio()
    else:
        main_http(host=host, port=port)


if __name__ == "__main__":
    app()
