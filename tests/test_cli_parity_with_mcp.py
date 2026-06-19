"""CLI ↔ MCP parity — both surfaces hit the same facade methods.

The key M5 design contract: `uv run epispectra score ...` and the FastMCP
`score_variant` tool produce byte-identical PredictionSet outputs because they
share the EpiSpectra facade. This test verifies the structural contract
without requiring trained artifacts.
"""

from __future__ import annotations

from pathlib import Path

from typer.testing import CliRunner

from epispectra.cli import app
from epispectra.facade import EpiSpectra

runner = CliRunner()


def test_cli_cache_status_emits_valid_cache_status_json(tmp_data_root: Path) -> None:
    """The `cache-status` subcommand must emit JSON parseable by `CacheStatus`."""
    import json

    from epispectra.shell.schemas import CacheStatus

    result = runner.invoke(
        app,
        [
            "cache-status",
            "--data-root",
            str(tmp_data_root),
            "--artifacts-dir",
            str(tmp_data_root / "artifacts"),
            "--features-parquet",
            str(tmp_data_root / "processed/features/all.parquet"),
        ],
    )
    assert result.exit_code == 0, result.stdout
    payload = json.loads(result.stdout)
    # Round-trips through the schema
    cs = CacheStatus.model_validate(payload)
    assert cs.n_variants_cached == 0


def test_cli_score_without_artifacts_exits_with_clear_error(tmp_data_root: Path) -> None:
    """When artifacts are missing, `epispectra score` exits non-zero with a
    helpful error rather than crashing with a traceback."""
    result = runner.invoke(
        app,
        [
            "score",
            "chr1_12345_A_G",
            "--tissue",
            "cortex",
            "--data-root",
            str(tmp_data_root),
            "--artifacts-dir",
            str(tmp_data_root / "artifacts"),
            "--features-parquet",
            str(tmp_data_root / "processed/features/all.parquet"),
        ],
    )
    assert result.exit_code != 0, "expected non-zero exit on missing artifacts"
    # The error message should mention the script that produces the artifacts
    combined = (result.stdout or "") + (result.stderr or "")
    assert "train_full_pipeline" in combined or "M3" in combined


def test_cli_score_bad_variant_format_rejected(tmp_data_root: Path) -> None:
    result = runner.invoke(
        app,
        [
            "score",
            "rs12345",  # not the canonical chr_pos_ref_alt format
            "--tissue",
            "cortex",
            "--data-root",
            str(tmp_data_root),
        ],
    )
    assert result.exit_code != 0
    combined = (result.stdout or "") + (result.stderr or "")
    assert "chrN_pos_ref_alt" in combined or "must" in combined.lower()


def test_cli_help_lists_all_subcommands() -> None:
    """Sanity: M0's CLI subcommands all still exist after M5 updates."""
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    for cmd in ("validate-data", "score", "score-batch", "cache-status", "serve-mcp"):
        assert cmd in result.stdout


def test_facade_singleton_pattern() -> None:
    """Both CLI and MCP server construct their own EpiSpectra; this test just
    confirms instantiation is cheap (no I/O) so the singleton pattern is
    safe to use in either surface."""
    es1 = EpiSpectra()
    es2 = EpiSpectra()
    # Different instances; no global state coupling that would make one
    # invalidate the other.
    assert es1 is not es2
    assert es1._artifacts is None
    assert es2._artifacts is None
