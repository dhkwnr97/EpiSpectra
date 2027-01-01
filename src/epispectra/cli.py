"""Command line entry point.

Exit codes: 0 for success, 1 for a failure while running, 2 for a wrong call (config, input
files, bundle or stage name). Results go to stdout, warnings and errors to stderr.
"""

from __future__ import annotations

import json
import logging
import os
from importlib import resources
from pathlib import Path
from typing import Annotated, NoReturn

import typer
import yaml
from polars.exceptions import PolarsError

from epispectra import __version__
from epispectra.bundle.manifest import BundleError, verify_bundle
from epispectra.bundle.reader import Bundle
from epispectra.config import load_config
from epispectra.core.eb import LocusBatch
from epispectra.m0.liftover import Lifter
from epispectra.m0.refseq import RefGenome
from epispectra.pipeline import STAGES, RunContext, UsageError, dry_run_report, run_pipeline
from epispectra.provenance import API_KEY_ENV, redact

app = typer.Typer(no_args_is_help=True)
bundle_app = typer.Typer(no_args_is_help=True, help="Work with an annotation bundle.")
app.add_typer(bundle_app, name="bundle")
panel_app = typer.Typer(no_args_is_help=True, help="Estimate prior weights (bundle authors).")
app.add_typer(panel_app, name="panel")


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


def _fail(message: str, code: int) -> NoReturn:
    """Print the message to stderr without the API key and exit."""
    typer.echo(f"Error: {redact(message, [os.environ.get(API_KEY_ENV, '')])}", err=True)
    raise typer.Exit(code)


@app.command()
def init(
    path: Annotated[Path, typer.Argument(help="File to write.")] = Path("config.yaml"),
) -> None:
    """Write a commented config template. An existing file is never overwritten."""
    template = resources.files("epispectra") / "templates" / "config.template.yaml"
    text = template.read_text(encoding="utf-8")
    try:
        with path.open("x", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
    except FileExistsError:
        _fail(f"{path} exists already and was not changed", 2)
    except OSError as error:
        _fail(f"cannot write {path}: {error.strerror}", 1)
    typer.echo(str(path))


@app.command()
def run(
    config: Annotated[Path, typer.Argument(help="Config file; see `epispectra init`.")],
    stage: Annotated[
        list[str] | None,
        typer.Option(
            "--stage",
            metavar="NAME",
            help=f"Run only this stage; may be repeated. One of: {', '.join(STAGES)}.",
        ),
    ] = None,
    resume: Annotated[
        bool,
        typer.Option(
            "--resume", help="Continue the latest run of this config, skipping finished stages."
        ),
    ] = False,
    dry_run: Annotated[
        bool,
        typer.Option(
            "--dry-run", help="Stop before the lookups and print their number and expected time."
        ),
    ] = False,
) -> None:
    """Run the pipeline. The last line of the output is the run directory."""
    try:
        cfg = load_config(config)
    except (OSError, ValueError, yaml.YAMLError) as error:
        _fail(f"config {config}: {error}", 2)
    try:
        run_dir = run_pipeline(cfg, stage or None, resume=resume, dry_run=dry_run)
        if dry_run:
            report = dry_run_report(RunContext(cfg, run_dir, logging.getLogger(__name__)))
            typer.echo(json.dumps(report, indent=2))
            if report["hours_high"] > 24:
                typer.echo("Warning: the lookups may take more than 24 hours", err=True)
    except UsageError as error:
        _fail(str(error), 2)
    except Exception as error:  # typer would print a traceback with local variables
        _fail(f"{type(error).__name__}: {error}", 1)
    typer.echo(str(run_dir))


@bundle_app.command("verify")
def bundle_verify(
    directory: Annotated[Path, typer.Argument(metavar="DIR", help="Bundle directory.")],
) -> None:
    """Check the files of a bundle; print one line per problem and exit 1 if there is one."""
    problems = verify_bundle(directory)
    for problem in problems:
        typer.echo(problem)
    if problems:
        raise typer.Exit(1)
    # Without the path: a console may not be able to print every character of it.
    typer.echo("Bundle verified: no problems found")


@panel_app.command("fit")
def panel_fit(
    traits: Annotated[Path, typer.Option(metavar="TSV", help="Table of the panel traits.")],
    sumstats_dir: Annotated[
        Path,
        typer.Option(
            metavar="DIR",
            help="One file <trait_id>.* per trait, with an optional <trait_id>.yaml "
            "that names its columns.",
        ),
    ],
    bundle: Annotated[Path, typer.Option(metavar="DIR", help="Bundle directory.")],
    genome: Annotated[Path, typer.Option(metavar="FASTA", help="hg38 reference sequence.")],
    controls: Annotated[
        Path, typer.Option(metavar="TSV", help="Windows to leave out: chrom, start, end, name.")
    ],
    reference_trait: Annotated[
        str, typer.Option(metavar="NAME", help="Trait that must not be in the panel.")
    ],
    out: Annotated[Path, typer.Option(metavar="DIR", help="Output directory.")],
    chain: Annotated[
        Path | None, typer.Option(metavar="FILE", help="hg19 to hg38 chain file.")
    ] = None,
) -> None:
    """Estimate the local prior weights from a panel of GWAS."""
    # Imported here so that the other commands do not load the estimation.
    from epispectra.panel.fit import build_trait_batch, fit_panel, validation_table
    from epispectra.panel.report import write_panel_outputs
    from epispectra.panel.traits import (
        EST_CHROMS,
        VAL_CHROMS,
        check_panel_conditions,
        find_sumstats,
        load_columns,
        load_controls,
        load_panel_traits,
    )

    # Every input is looked at before the first trait is read.
    try:
        panel = load_panel_traits(traits)
        windows = load_controls(controls)
        annotations = Bundle(bundle)
        groups = annotations.groups()
        for trait in panel:
            annotations.resolve_groups(trait.context_groups)
        reference = RefGenome(genome)
        lifter = None if chain is None else Lifter(chain)
        if lifter is None and any(trait.build == "hg19" for trait in panel):
            raise ValueError("--chain is required: the panel has hg19 summary statistics")
        files = {t.trait_id: find_sumstats(sumstats_dir, t.trait_id) for t in panel}
        columns = {t.trait_id: load_columns(sumstats_dir, t.trait_id) for t in panel}
        out.mkdir(parents=True, exist_ok=True)
    except Exception as error:  # whatever a reader raises, the input is at fault
        _fail(f"{type(error).__name__}: {error}", 2)

    def build(chroms: tuple[str, ...]) -> dict[str, LocusBatch]:
        found: dict[str, LocusBatch] = {}
        kind = "estimation" if chroms == EST_CHROMS else "validation"
        for trait in panel:  # one at a time, which bounds the memory
            name = trait.trait_id
            try:
                found[name] = build_trait_batch(
                    trait,
                    files[name],
                    annotations,
                    reference,
                    lifter,
                    windows,
                    chroms,
                    columns=columns[name],
                ).batch
            except (ValueError, OSError, EOFError, BundleError, PolarsError) as error:
                _fail(f"trait {name}: {type(error).__name__}: {error}", 2)
            except Exception as error:
                _fail(f"trait {name}: {type(error).__name__}: {error}", 1)
            typer.echo(f"{name}: {found[name].n_loci} {kind} loci")
        return found

    estimation = build(EST_CHROMS)
    try:
        violations = check_panel_conditions(
            panel,
            {name: batch.n_loci for name, batch in estimation.items()},
            dict(groups.select("group", "family").iter_rows()),
            reference_trait,
        )
        if violations:
            for violation in violations:
                typer.echo(violation, err=True)
            _fail("the panel conditions are violated; nothing was estimated", 1)
        fit = fit_panel(estimation, {t.trait_id: t.ancestry for t in panel})
        del estimation
        validation = validation_table(build(VAL_CHROMS), fit.theta)
        write_panel_outputs(
            fit,
            panel,
            validation,
            out,
            violations=violations,
            reference_trait=reference_trait,
        )
    except typer.Exit:
        raise
    except Exception as error:  # typer would print a traceback with local variables
        _fail(f"{type(error).__name__}: {error}", 1)
    typer.echo(str(out))
