"""EpiSpectra CLI — `uv run epispectra ...`.

The CLI is a thin shell around `epispectra.facade.EpiSpectra`. Same code paths
as the Python API, so numerical outputs are byte-identical (verified by
`tests/test_cli_parity_with_mcp.py` in M5).

Per Context7 (typer 0.12): use `typer.Typer(no_args_is_help=True)` and register
commands with `@app.command()`. Type hints on parameters drive arg parsing.
"""

from __future__ import annotations

from pathlib import Path

import typer

app: typer.Typer = typer.Typer(
    name="epispectra",
    help="Non-coding variant interpretation via spectral lenses + conformal UQ.",
    no_args_is_help=True,
    rich_markup_mode="rich",
    pretty_exceptions_show_locals=False,
)


@app.command("validate-data")
def validate_data_cmd(
    data_root: Path = typer.Option(
        Path("epispectra_data"),
        "--data-root",
        help="Directory containing raw/, interim/, processed/, artifacts/.",
    ),
) -> None:
    """Check that raw data files you placed under `data-root/raw/` are present.

    Prints a list of present + missing files with a download URL hint per missing
    item. EpiSpectra never auto-downloads — you collect manually.
    """
    from epispectra.facade import EpiSpectra

    es = EpiSpectra(data_root=data_root)
    report = es.validate_data()

    typer.echo(f"Present: {len(report['present'])} files")
    typer.echo(f"Missing: {len(report['missing'])} files")
    if report["missing"]:
        typer.echo("\nMissing files:")
        for path in report["missing"]:
            typer.echo(f"  - {path}")
        typer.echo("\nRemediation:")
        for hint in report["remediation"]:
            typer.echo(f"  {hint}")
        raise typer.Exit(code=1)


@app.command("score")
def score_cmd(
    variant: str = typer.Argument(..., help="Variant ID, e.g. chr1_12345_A_G."),
    tissue: str = typer.Option(..., "--tissue", help="Tissue identifier, e.g. cortex."),
    disease: str | None = typer.Option(
        None, "--disease", help="Optional disease context, e.g. AD."
    ),
) -> None:
    """Score one variant through L1 → L6 (implemented in M3)."""
    from epispectra.facade import EpiSpectra

    es = EpiSpectra()
    result = es.score(variant, tissue=tissue, disease=disease)
    typer.echo(result.model_dump_json(indent=2))


@app.command("score-batch")
def score_batch_cmd(
    variants_tsv: Path = typer.Argument(..., help="TSV file with a `variant_id` column."),
    tissue: str = typer.Option(..., "--tissue"),
    disease: str | None = typer.Option(None, "--disease"),
    out: Path = typer.Option(Path("scores.tsv"), "--out", help="Output TSV path."),
) -> None:
    """Score many variants from a TSV (implemented in M3)."""
    from epispectra.facade import EpiSpectra

    _ = out  # silence linter; consumed in M3
    _ = variants_tsv
    es = EpiSpectra()
    es.score_batch([], tissue=tissue, disease=disease)


@app.command("cache-status")
def cache_status_cmd() -> None:
    """Show AlphaGenome Zarr cache occupancy (implemented in M1)."""
    from epispectra.facade import EpiSpectra

    es = EpiSpectra()
    status = es.cache_status()
    typer.echo(status.model_dump_json(indent=2))


@app.command("serve-mcp")
def serve_mcp_cmd(
    host: str = typer.Option("127.0.0.1", "--host"),
    port: int = typer.Option(8765, "--port"),
) -> None:
    """Run the FastMCP server for Claude Desktop integration (implemented in M5)."""
    _ = (host, port)
    raise NotImplementedError(
        "epispectra serve-mcp is implemented in phase M5 (usability shell)."
    )


def main() -> None:
    """Module entry point (also the `[project.scripts]` target)."""
    app()


if __name__ == "__main__":
    main()
