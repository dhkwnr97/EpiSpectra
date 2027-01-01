"""Command line entry point. Subcommands are added by later modules."""

from __future__ import annotations

from typing import Annotated

import typer

from epispectra import __version__

app = typer.Typer(no_args_is_help=True)


def _print_version(value: bool) -> None:
    if value:
        typer.echo(__version__)
        raise typer.Exit


@app.callback()
def main_options(
    version: Annotated[
        bool,
        typer.Option(
            "--version",
            callback=_print_version,
            is_eager=True,
            help="Show the version and exit.",
        ),
    ] = False,
) -> None:
    """Fine-mapping with an evidence ledger and mechanism cards."""
