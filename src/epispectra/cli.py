"""EpiSpectra CLI — `uv run epispectra ...`.

The CLI is a thin shell around `epispectra.facade.EpiSpectra`. Same code paths
as the Python API and the FastMCP tools, so numerical outputs are
byte-identical (verified by `tests/test_cli_parity_with_mcp.py`).

Per Context7 (typer 0.12): use `typer.Typer(no_args_is_help=True)` and register
commands with `@app.command()`. Type hints on parameters drive arg parsing.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import typer

if TYPE_CHECKING:
    pass


app: typer.Typer = typer.Typer(
    name="epispectra",
    help="Non-coding variant interpretation via spectral lenses + conformal UQ.",
    no_args_is_help=True,
    rich_markup_mode="rich",
    pretty_exceptions_show_locals=False,
)


def _parse_variant_id(variant: str) -> tuple[str, int, str, str]:
    """`chr1_12345_A_G` → ('chr1', 12345, 'A', 'G'). Raises on malformed."""
    parts = variant.split("_")
    if len(parts) != 4:
        raise typer.BadParameter(
            f"variant must be 'chrN_pos_ref_alt', got {variant!r}"
        )
    chrom, pos_s, ref, alt = parts
    try:
        pos = int(pos_s)
    except ValueError as exc:
        raise typer.BadParameter(f"position must be int, got {pos_s!r}") from exc
    if not chrom.startswith("chr"):
        raise typer.BadParameter(f"chromosome must start with 'chr', got {chrom!r}")
    return chrom, pos, ref.upper(), alt.upper()


@app.command("validate-data")
def validate_data_cmd(
    data_root: Path = typer.Option(
        Path("epispectra_data"),
        "--data-root",
        help="Directory containing raw/, interim/, processed/, artifacts/.",
    ),
) -> None:
    """Check raw data files placed under `data-root/raw/`.

    Prints a list of present + missing files with a download URL hint per missing
    item. EpiSpectra never auto-downloads — you collect manually.
    """
    from epispectra.facade import EpiSpectra  # noqa: PLC0415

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
    data_root: Path = typer.Option(Path("epispectra_data"), "--data-root"),
    artifacts_dir: Path = typer.Option(
        Path("epispectra_data/artifacts"), "--artifacts-dir",
    ),
    features_parquet: Path = typer.Option(
        Path("epispectra_data/processed/features/all.parquet"),
        "--features-parquet",
    ),
) -> None:
    """Score one variant through L1 → L6."""
    from epispectra.facade import ArtifactsNotFoundError, EpiSpectra  # noqa: PLC0415

    # Validate format early
    _parse_variant_id(variant)

    es = EpiSpectra(
        data_root=data_root,
        artifacts_dir=artifacts_dir,
        features_parquet=features_parquet,
    )
    try:
        result = es.score(variant, tissue=tissue, disease=disease)
    except ArtifactsNotFoundError as exc:
        typer.echo(f"ERROR: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    except FileNotFoundError as exc:
        typer.echo(f"ERROR: {exc}", err=True)
        raise typer.Exit(code=3) from exc

    typer.echo(result.model_dump_json(indent=2))


@app.command("score-batch")
def score_batch_cmd(
    variants_tsv: Path = typer.Argument(..., help="TSV file with a `variant_id` column."),
    tissue: str = typer.Option(..., "--tissue"),
    disease: str | None = typer.Option(None, "--disease"),
    out: Path = typer.Option(Path("scores.tsv"), "--out", help="Output TSV path."),
    data_root: Path = typer.Option(Path("epispectra_data"), "--data-root"),
    artifacts_dir: Path = typer.Option(
        Path("epispectra_data/artifacts"), "--artifacts-dir",
    ),
    features_parquet: Path = typer.Option(
        Path("epispectra_data/processed/features/all.parquet"),
        "--features-parquet",
    ),
) -> None:
    """Score many variants from a TSV."""
    import polars as pl  # noqa: PLC0415

    from epispectra.facade import ArtifactsNotFoundError, EpiSpectra  # noqa: PLC0415

    df = pl.read_csv(variants_tsv, separator="\t")
    if "variant_id" not in df.columns:
        raise typer.BadParameter(
            f"variants_tsv {variants_tsv} must contain a `variant_id` column"
        )
    variants = df["variant_id"].to_list()

    es = EpiSpectra(
        data_root=data_root,
        artifacts_dir=artifacts_dir,
        features_parquet=features_parquet,
    )
    try:
        results = es.score_batch(variants, tissue=tissue, disease=disease)
    except (ArtifactsNotFoundError, FileNotFoundError) as exc:
        typer.echo(f"ERROR: {exc}", err=True)
        raise typer.Exit(code=2) from exc

    rows = [r.model_dump() for r in results]
    pl.DataFrame(rows).write_csv(out, separator="\t")
    typer.echo(f"Wrote {len(rows)} rows → {out}")


@app.command("cache-status")
def cache_status_cmd(
    data_root: Path = typer.Option(Path("epispectra_data"), "--data-root"),
    artifacts_dir: Path = typer.Option(
        Path("epispectra_data/artifacts"), "--artifacts-dir",
    ),
    features_parquet: Path = typer.Option(
        Path("epispectra_data/processed/features/all.parquet"),
        "--features-parquet",
    ),
) -> None:
    """Show AlphaGenome Zarr cache occupancy + manifest health."""
    from epispectra.facade import EpiSpectra  # noqa: PLC0415

    es = EpiSpectra(
        data_root=data_root,
        artifacts_dir=artifacts_dir,
        features_parquet=features_parquet,
    )
    typer.echo(es.cache_status().model_dump_json(indent=2))


@app.command("serve-mcp")
def serve_mcp_cmd(
    host: str = typer.Option("127.0.0.1", "--host"),
    port: int = typer.Option(8765, "--port"),
    stdio: bool = typer.Option(False, "--stdio"),
) -> None:
    """Run the FastMCP server (M5)."""
    from epispectra.shell.mcp_server import main_http, main_stdio  # noqa: PLC0415

    if stdio:
        main_stdio()
    else:
        main_http(host=host, port=port)


def main() -> None:
    """Module entry point (also the `[project.scripts]` target)."""
    app()


if __name__ == "__main__":
    main()
