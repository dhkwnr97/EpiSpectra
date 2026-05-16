"""`uv run epispectra --help` exits 0 and lists every subcommand the roadmap promises.

Uses typer's CliRunner per Context7's typer 0.12 docs (no subprocess; pure
in-process invocation).
"""

from __future__ import annotations

from typer.testing import CliRunner

from epispectra.cli import app

runner = CliRunner()


def test_top_level_help_exits_zero() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0, result.stdout


def test_help_lists_all_subcommands() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    for cmd in ("validate-data", "score", "score-batch", "cache-status", "serve-mcp"):
        assert cmd in result.stdout, f"subcommand {cmd!r} missing from --help"


def test_score_help_exits_zero() -> None:
    result = runner.invoke(app, ["score", "--help"])
    assert result.exit_code == 0
    assert "tissue" in result.stdout.lower()
    assert "variant" in result.stdout.lower()


def test_score_without_required_args_exits_nonzero() -> None:
    """Missing required args produce a usage error (exit ≠ 0), not a stack trace."""
    result = runner.invoke(app, ["score"])
    assert result.exit_code != 0
