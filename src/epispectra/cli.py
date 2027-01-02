"""Command line entry point.

Exit codes: 0 for success, 1 for a failure while running, 2 for a wrong call (config, input
files, bundle or stage name). Results go to stdout, warnings and errors to stderr.
"""

from __future__ import annotations

import dataclasses
import importlib
import json
import logging
import os
import platform
import re
import sys
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from importlib import resources
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Literal, NoReturn

import typer
import yaml
from polars.exceptions import PolarsError

from epispectra import __version__
from epispectra.bundle import fetch
from epispectra.bundle.download import FetchError
from epispectra.bundle.manifest import MANIFEST_NAME, BundleError, verify_bundle
from epispectra.bundle.reader import Bundle
from epispectra.config import Config, RuntimeConfig, load_config
from epispectra.core.eb import LocusBatch
from epispectra.m0.harmonize import too_many_strand_flipped
from epispectra.m0.liftover import Lifter
from epispectra.m0.refseq import RefGenome
from epispectra.m2.atlas import AVI_SCORER, AtlasBackend, AtlasError, probe_lookups
from epispectra.m2.backend import BackendAuthError
from epispectra.m2.transform import load_ag_transform
from epispectra.pipeline import (
    STAGES,
    THROUGHPUT_FILE,
    RunContext,
    UsageError,
    dry_run_report,
    rebuild_reports,
    run_pipeline,
)
from epispectra.provenance import API_KEY_ENV, redact
from epispectra.schemas import atomic_path

if TYPE_CHECKING:
    from epispectra.panel.fit import M0Counts
    from epispectra.panel.traits import PanelTrait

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


@app.command()
def report(
    run_dir: Annotated[Path, typer.Argument(metavar="RUN_DIR", help="Directory of a run.")],
) -> None:
    """Write the cards and reports of a run again from its saved stage outputs.

    The `cards` section of RUN_DIR/config.resolved.yaml applies. The last line of the output
    is the summary file.

    Make the measurement report of a run (scripts/v2/reference_run_report.py) before this
    command: it replaces the record of stage m6, with its time and peak memory.
    """
    try:
        rebuild_reports(run_dir)
    except UsageError as error:
        _fail(str(error), 2)
    except Exception as error:  # typer would print a traceback with local variables
        _fail(f"{type(error).__name__}: {error}", 1)
    typer.echo(_printable(run_dir / "reports" / "summary.md"))


@app.command()
def validate(
    which: Annotated[
        str,
        typer.Option(metavar="LIST", help="Validation items, separated by commas: v1 to v6."),
    ],
    spec: Annotated[
        Path,
        typer.Option(metavar="FILE", help="YAML file that names the inputs of the validation."),
    ],
    out: Annotated[Path, typer.Option(metavar="DIR", help="Output directory.")],
    holdout: Annotated[
        bool,
        typer.Option(
            "--holdout", help="Also read chr8 and chr22. Each use is recorded in the repository."
        ),
    ] = False,
    reason: Annotated[
        str | None,
        typer.Option(metavar="TEXT", help="With --holdout: why they are read again."),
    ] = None,
) -> None:
    """Validate the method (needs the `dev` extra). The last line of the output is the report."""
    # Imported here so that the other commands do not load the validation.
    from epispectra.validate import VIOLATED, run_validation

    try:
        outcome = run_validation(which, spec, out, holdout=holdout, reason=reason)
    except UsageError as error:
        _fail(str(error), 2)
    except Exception as error:  # typer would print a traceback with local variables
        _fail(f"{type(error).__name__}: {error}", 1)
    typer.echo(_printable(outcome.report))
    if outcome.violated:
        _fail(f"{VIOLATED}; see the report", 1)


# The core dependencies, and the parts of the client that the Atlas backend loads.
_CORE_MODULES = (
    "numpy",
    "scipy",
    "polars",
    "pyarrow",
    "pydantic",
    "yaml",
    "typer",
    "httpx",
    "jinja2",
    "zstandard",
    "pyfaidx",
    "pyliftover",
    "alphagenome.atlas.atlas",
    "alphagenome.data.genome",
)
_TRIAL_LOOKUPS = 20
_TRIAL_START = 1_000_000  # on chr1; the SNVs are taken from the reference genome
_ESTIMATED_LOOKUPS = (30_000, 60_000)
_DEFAULT_GENOME = Path("reference/hg38.fa")  # where `bundle fetch --reference` puts it


class _Report:
    """The lines of ``doctor``; ``failed`` counts the checks that a run needs and lacks."""

    def __init__(self) -> None:
        self.failed = 0

    def line(self, name: str, text: str, ok: bool = True) -> None:
        self.failed += not ok
        shown = redact(text, [os.environ.get(API_KEY_ENV, "")])
        typer.echo(_printable(f"{name}: {'' if ok else 'FAIL '}{shown}"))

    def file(self, name: str, path: Path) -> None:
        found = path.is_file()
        self.line(name, "found" if found else f"no such file: {path}", found)


def _check_installation(report: _Report) -> None:
    supported = (3, 11) <= sys.version_info[:2] < (3, 13)
    needed = "" if supported else ", but 3.11 or 3.12 is needed"
    report.line("Python", f"{platform.python_version()}{needed}", supported)
    broken: list[str] = []
    for name in _CORE_MODULES:
        try:
            importlib.import_module(name)
        except Exception as error:  # also a broken binary, not only a missing package
            broken.append(f"{name} ({type(error).__name__})")
    report.line(
        "Packages", f"cannot import {', '.join(broken)}" if broken else "all import", not broken
    )


def _check_files(report: _Report, cfg: Config) -> None:
    """The bundle and the reference files that ``cfg`` names."""
    root = cfg.reference.bundle
    problems = verify_bundle(root, checksums=False)
    report.line(
        "Bundle",
        f"{root}: {'; '.join(problems)}" if problems else "found, checksums not compared",
        not problems,
    )
    try:
        load_ag_transform(Bundle(root))
        report.line("ag_transform.json", "ok")
    except BundleError as error:
        if cfg.sequence.backend == "none":
            report.line("ag_transform.json", f"not usable; a backend needs it ({error})")
        else:
            report.line("ag_transform.json", str(error), ok=False)
    report.file("Reference FASTA", cfg.reference.genome)
    if cfg.input.build == "hg38" or cfg.reference.chain is None:  # a run reads none
        report.line("Chain file", "not needed")
    else:
        report.file("Chain file", cfg.reference.chain)


def _trial_snvs(genome: RefGenome) -> list[str]:
    """SNVs at consecutive positions, with the REF of the reference genome."""
    lengths = genome.lengths()
    chrom = "chr1" if "chr1" in lengths else next(iter(lengths))
    start = min(_TRIAL_START, lengths[chrom] // 2)
    found: list[str] = []
    for offset, ref in enumerate(genome.fetch(chrom, start, start + 10_000)):
        if ref in "ACGT":
            alt = "ACGT"[("ACGT".index(ref) + 1) % 4]
            found.append(f"{chrom}:{start + offset + 1}:{ref}:{alt}")
        if len(found) == _TRIAL_LOOKUPS:
            break
    return found


def _trial_lookups(report: _Report, cfg: Config | None) -> None:
    """Measure the lookup rate, say how long a run takes and keep the rate."""
    name = "Trial lookups"
    genome = _DEFAULT_GENOME if cfg is None else cfg.reference.genome
    if not genome.is_file():
        report.line(name, "not run: they take their variants from the reference genome")
        return
    workers = 10 if cfg is None else cfg.sequence.max_workers
    try:
        variants = _trial_snvs(RefGenome(genome))
        backend = AtlasBackend.from_env(max_workers=workers)
        # Only the service's scorer list tells whether a run can take the AVI score.
        if cfg is not None and cfg.prior.ag_source == "avi" and not backend.has_avi:
            report.line(
                "prior.ag_source",
                f'"avi", but the Atlas lists no scorer {AVI_SCORER}: '
                "set prior.ag_source: context_max",
                ok=False,
            )
        probe = probe_lookups(backend, variants)
    except (AtlasError, BackendAuthError) as error:  # their messages are this package's
        report.line(name, str(error), ok=False)
        return
    except Exception as error:  # the text of another error may quote a request
        report.line(name, type(error).__name__, ok=False)
        return
    rate = probe.variants_per_second
    report.line(
        name,
        f"{probe.ok} of {len(variants)} found, {rate:.2f} variants/s with {workers} workers",
    )
    source = "avi" if cfg is None else cfg.prior.ag_source
    what, carried = (
        ("AVI score", probe.with_avi)
        if source == "avi"
        else ("track quantile", probe.with_quantile)
    )
    report.line(
        f"Score of prior.ag_source {source}",
        f"{what} carried by {carried} of the {probe.ok} found variants",
    )
    times = "; ".join(f"{n:,} lookups: {n / rate / 3600:.1f} h" for n in _ESTIMATED_LOOKUPS)
    report.line(
        "Estimated time",
        f"rough estimate from {len(variants)} lookups, without rate limits and retries; {times}",
    )
    path = (RuntimeConfig() if cfg is None else cfg.runtime).cache_dir / THROUGHPUT_FILE
    kept = {
        "variants_per_second": rate,
        "variants": len(variants),
        "max_workers": workers,
        "measured": datetime.now(UTC).isoformat(),
    }
    try:
        with atomic_path(path) as temporary:
            temporary.write_text(json.dumps(kept) + "\n", encoding="utf-8", newline="\n")
    except OSError as error:
        report.line(THROUGHPUT_FILE, f"cannot write {path} ({type(error).__name__})", ok=False)
    else:
        report.line(THROUGHPUT_FILE, f"written to {path}")


@app.command()
def doctor(
    config: Annotated[
        Path | None,
        typer.Argument(help="Config file; without it the bundle and reference are not checked."),
    ] = None,
    no_network: Annotated[
        bool, typer.Option("--no-network", help="Do not send any trial lookup.")
    ] = False,
) -> None:
    """Check the setup before a long run; exit 1 if something that it needs is missing."""
    report = _Report()
    _check_installation(report)
    cfg = None
    if config is None:
        report.line("Config", "not given: bundle and reference files are not checked")
    else:
        try:
            cfg = load_config(config)
            report.line("Config", "ok")
        except (OSError, ValueError, yaml.YAMLError) as error:
            report.line("Config", f"{config}: {error}", ok=False)
    if cfg is not None:
        _check_files(report, cfg)
    backend = "atlas" if cfg is None else cfg.sequence.backend
    has_key = bool(os.environ.get(API_KEY_ENV))
    report.line(
        "API key",
        "set" if has_key else f"not set (environment variable {API_KEY_ENV})",
        has_key or backend == "none",
    )
    report.line("Backend", backend)
    if no_network or backend != "atlas" or not has_key or (config is not None and cfg is None):
        report.line("Trial lookups", "not run")
    else:
        _trial_lookups(report, cfg)
    if report.failed:
        typer.echo(f"{report.failed} check(s) failed")
        raise typer.Exit(1)
    typer.echo("All needed checks passed")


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


def _printable(text: object) -> str:
    """Text that the console can print: a path may hold characters that it cannot."""
    encoding = sys.stdout.encoding or "utf-8"
    return str(text).encode(encoding, "backslashreplace").decode(encoding)


_CHAIN_TERMS = (
    "The chain file was not downloaded. UCSC chain files are free for non-commercial use by\n"
    "independent researchers and nonprofit organizations; other use needs a commercial licence,\n"
    f"and using them indicates acceptance of UCSC's terms: {fetch.CHAIN_LICENCE_URL}\n"
    "To download it, add --accept-chain-terms."
)


def _work_dir(dest: Path, work: Path | None, keep: bool) -> Path:
    """The checked work directory of a build from the sources."""
    from epispectra.bundle_build.build import check_work_dir

    if work is None:
        absolute = Path(os.path.abspath(dest))  # also "." has a name then
        work = absolute.with_name(f"{absolute.name}.work")
    try:
        check_work_dir(work, dest, to_remove=not keep)
    except ValueError as error:
        _fail(str(error), 2)
    return work


def _report_unbuilt(dest: Path) -> None:
    """Say what a fetched bundle lacks, and how to get it."""
    from epispectra.bundle_build import build

    unbuilt, without_step = build.missing_components(dest)
    if unbuilt:
        typer.echo(
            "The bundle is not complete yet. Still to be built from their sources: "
            f"{', '.join(unbuilt)}\nThis downloads {build.download_bytes(dest, unbuilt):,} bytes. "
            "To do it, add --build-from-source."
        )
    if without_step:
        typer.echo(f"Cannot be built by this version: {', '.join(without_step)}")


def _check_record(record: str | None, dest: Path, reference: bool, build_from_source: bool) -> None:
    """Refuse a call that names neither a record nor anything else to do."""
    if record is not None:
        if not re.fullmatch(r"[0-9]+", record):
            _fail(f"record id {record!r} is not a number", 2)
    elif build_from_source:
        if not (dest / MANIFEST_NAME).is_file():
            _fail(f"{dest} holds no bundle to complete; give a record with --record ID", 2)
    elif not reference:
        _fail("no record is published yet; give one with --record ID", 2)


def _build_components(dest: Path, work: Path, keep: bool) -> None:
    """Build what the bundle in ``dest`` does not ship, and report it."""
    from epispectra.bundle_build import build

    try:
        built = build.build_from_source(dest, work)
        if not keep:
            build.remove_work(work, dest)
    except ValueError as error:
        _fail(str(error), 1)
    typer.echo(f"Built from their sources: {', '.join(built) or 'nothing was missing'}")
    unbuilt = fetch.unbuilt_components(dest)
    if unbuilt:
        typer.echo(f"The bundle still lacks what this version cannot build: {', '.join(unbuilt)}")
    else:
        typer.echo("The bundle is complete")


# The default directories are those of the config that `init` writes.
@bundle_app.command("fetch")
def bundle_fetch(
    record: Annotated[
        str | None,
        typer.Option(metavar="ID", help="Zenodo record of the bundle."),
    ] = None,
    dest: Annotated[Path, typer.Option(metavar="DIR", help="Directory of the bundle.")] = Path(
        "bundle"
    ),
    optional: Annotated[
        bool, typer.Option("--optional", help="Also download the optional files of the bundle.")
    ] = False,
    reference: Annotated[
        bool, typer.Option("--reference", help="Also download the hg38 FASTA from UCSC.")
    ] = False,
    reference_dest: Annotated[
        Path, typer.Option(metavar="DIR", help="Directory of the reference files.")
    ] = Path("reference"),
    accept_chain_terms: Annotated[
        bool,
        typer.Option(
            "--accept-chain-terms",
            help="With --reference: also download the hg19 to hg38 chain file, under "
            "UCSC's licence for chain files.",
        ),
    ] = False,
    build_from_source: Annotated[
        bool,
        typer.Option(
            "--build-from-source",
            help="Also build the components that the bundle does not ship, from their "
            "original sources. Without a record, the bundle already in --dest is completed. "
            "bundle fetch takes some file names for its own and overwrites or deletes such "
            "files: <name>.part beside a bundle file in --dest, and hg38.download.gz, "
            "hg38.download.fa and the .part files of its downloads in --reference-dest.",
        ),
    ] = False,
    work: Annotated[
        Path | None,
        typer.Option(
            metavar="DIR",
            help="With --build-from-source: directory for downloads and work files; "
            "<dest>.work if not given.",
        ),
    ] = None,
    keep_work: Annotated[
        bool,
        typer.Option("--keep-work", help="Keep the work directory after a successful build."),
    ] = False,
) -> None:
    """Download the annotation bundle, and with --reference the reference genome."""
    record = record if record is not None else fetch.DEFAULT_RECORD
    if (work is not None or keep_work) and not build_from_source:
        _fail("--work and --keep-work need --build-from-source", 2)
    _check_record(record, dest, reference, build_from_source)
    # Looked at before the download, which takes long.
    folder = _work_dir(dest, work, keep_work) if build_from_source else None
    try:
        if record is not None:
            fetch.fetch_bundle(record, dest, optional)
            typer.echo(f"Bundle fetched into {_printable(dest)}")
            if folder is None:
                _report_unbuilt(dest)
        if folder is not None:
            _build_components(dest, folder, keep_work)
        if reference:
            paths = fetch.fetch_reference(reference_dest, accept_chain_terms)
            for name, path in paths.items():
                typer.echo(f"{name}: {_printable(path)}")
            if not accept_chain_terms:
                typer.echo(_CHAIN_TERMS)
    except fetch.DestinationError as error:
        _fail(str(error), 2)
    except typer.Exit:
        raise
    except (FetchError, BundleError) as error:
        _fail(str(error), 1)
    except Exception as error:  # typer would print a traceback with local variables
        _fail(f"{type(error).__name__}: {error}", 1)


@bundle_app.command("build")
def bundle_build(
    sources: Annotated[Path, typer.Option(metavar="TSV", help="List of the source files.")],
    work: Annotated[
        Path,
        typer.Option(metavar="DIR", help="Work directory; the bundle is made in DIR/bundle."),
    ],
    config: Annotated[
        Path | None,
        typer.Option(
            metavar="YAML",
            help="Build configuration; build.yaml beside the source list if not given.",
        ),
    ] = None,
    only: Annotated[
        str | None,
        typer.Option(metavar="STEPS", help="Run only these steps, separated by commas."),
    ] = None,
    version: Annotated[
        str | None,
        typer.Option(metavar="V", help="Bundle version, instead of the configured one."),
    ] = None,
    force: Annotated[
        bool,
        typer.Option(
            "--force", help="Run the steps also if they are up to date, and replace the bundle."
        ),
    ] = False,
) -> None:
    """Build the annotation bundle from its sources (bundle authors)."""
    from epispectra.bundle_build.build import build_bundle
    from epispectra.bundle_build.config import ConfigError

    try:
        ran = build_bundle(
            sources,
            work,
            config=config,
            only=None if only is None else only.split(","),
            version=version,
            force=force,
        )
    except ConfigError as error:
        _fail(str(error), 2)
    except (ValueError, FetchError, BundleError) as error:
        _fail(str(error), 1)
    except Exception as error:  # typer would print a traceback with local variables
        _fail(f"{type(error).__name__}: {error}", 1)
    typer.echo(f"Steps that ran: {', '.join(ran) or 'none, everything is up to date'}")


@bundle_app.command("pack")
def bundle_pack(
    directory: Annotated[Path, typer.Argument(metavar="DIR", help="Bundle directory.")],
    out: Annotated[
        Path, typer.Argument(metavar="OUT", help="Directory for the files of the record.")
    ],
) -> None:
    """Pack a bundle into the files of a Zenodo record (bundle authors)."""
    from epispectra.bundle_build.pack import pack_bundle

    if not directory.is_dir():
        _fail(f"{directory}: not a directory", 2)
    try:
        files = pack_bundle(directory, out)
        sizes = [(path.name, path.stat().st_size) for path in files]
    except ValueError as error:
        _fail(str(error), 2)
    except BundleError as error:
        _fail(str(error), 1)
    except Exception as error:  # typer would print a traceback with local variables
        _fail(f"{type(error).__name__}: {error}", 1)
    for name, size in sizes:
        typer.echo(f"{name}\t{size:,} bytes")
    typer.echo(f"total\t{sum(size for _, size in sizes):,} bytes in {len(sizes)} files")


def _ids(text: str | None) -> list[str] | None:
    """The IDs of a comma-separated option."""
    return None if text is None else [name.strip() for name in text.split(",")]


@panel_app.command("fetch")
def panel_fetch(
    traits: Annotated[Path, typer.Option(metavar="TSV", help="Table of the panel traits.")],
    out: Annotated[Path, typer.Option(metavar="DIR", help="Directory of the summary statistics.")],
    checksums: Annotated[
        Path | None,
        typer.Option(
            metavar="TSV",
            help="Also keep a copy of DIR/sumstats_checksums.tsv, the table of the "
            "fetched files, here.",
        ),
    ] = None,
    only: Annotated[
        str | None,
        typer.Option(metavar="TRAIT_ID,...", help="Fetch only these traits."),
    ] = None,
    submitted: Annotated[
        str | None,
        typer.Option(
            metavar="TRAIT_ID,...",
            help="Take the submitted file, not the harmonised one, of these traits.",
        ),
    ] = None,
) -> None:
    """Download the summary statistics of the panel and describe them for `panel fit`."""
    from epispectra.panel.fetch import CHECKSUMS_NAME, FetchResult, fetch_panel, load_checksums
    from epispectra.panel.traits import load_panel_traits

    try:
        panel = load_panel_traits(traits)
        wanted, theirs = _ids(only), _ids(submitted) or []
        named = [*(wanted or []), *theirs]
        unknown = sorted(set(named) - {trait.trait_id for trait in panel})
        if unknown:
            raise ValueError(f"not in the traits table: {', '.join(map(repr, unknown))}")
        if wanted is not None:
            panel = [trait for trait in panel if trait.trait_id in wanted]
        load_checksums(out / CHECKSUMS_NAME)
        if checksums is not None:
            load_checksums(checksums)
        out.mkdir(parents=True, exist_ok=True)
    except Exception as error:  # whatever a reader raises, the input is at fault
        _fail(f"{type(error).__name__}: {error}", 2)

    def report(result: FetchResult) -> None:
        word = "" if result.ok else "failed: "
        typer.echo(_printable(f"{result.trait_id}: {word}{result.message}"), err=not result.ok)

    try:
        results = fetch_panel(panel, out, checksums, submitted=theirs, report=report)
    except ValueError as error:
        _fail(str(error), 2)
    except Exception as error:  # typer would print a traceback with local variables
        _fail(f"{type(error).__name__}: {error}", 1)
    if not all(result.ok for result in results):
        raise typer.Exit(1)


def _panel_files(
    panel: Sequence[PanelTrait], sumstats_dir: Path
) -> tuple[dict[str, Path], dict[str, dict[str, str]], dict[str, Literal["hg19", "hg38"]]]:
    """The file of each trait, its column names and the builds that descriptions state.

    The files are checked against the record of the fetch, and their header lines
    against the column names.
    """
    from epispectra.panel.fetch import check_columns_of_files, check_record
    from epispectra.panel.traits import find_sumstats, load_build, load_columns

    files = {t.trait_id: find_sumstats(sumstats_dir, t.trait_id) for t in panel}
    columns = {t.trait_id: load_columns(sumstats_dir, t.trait_id) for t in panel}
    # The build of the table describes the study; a description, the file on disk.
    builds: dict[str, Literal["hg19", "hg38"]] = {}
    for trait in panel:
        build = load_build(sumstats_dir, trait.trait_id)
        if build is not None:
            builds[trait.trait_id] = build
    used = {t.trait_id: builds.get(t.trait_id, t.build) for t in panel}
    check_record(sumstats_dir, panel, files, used)
    check_columns_of_files(files, columns)
    return files, columns, builds


def _percent(part: int, whole: int) -> str:
    return f"{part / whole if whole else 0:.1%}"


def _row_counts(name: str, counts: M0Counts) -> str:
    """One line on what harmonisation did with the rows of a trait."""
    mismatched = counts.dropped.get("ref_mismatch", 0)
    return (
        f"{name}: {counts.rows_read} rows read, {counts.rows_kept} kept, "
        f"{mismatched} ref_mismatch ({_percent(mismatched, counts.rows_read)} of read), "
        f"{counts.strand_flipped} strand_flipped "
        f"({_percent(counts.strand_flipped, counts.rows_kept)} of kept)"
    )


def _report_trait(name: str, counts: M0Counts, n_loci: int, estimation: bool) -> None:
    """Say what a trait gave; its rows only once, in the pass for the estimation."""
    if estimation:
        typer.echo(_row_counts(name, counts))
    typer.echo(f"{name}: {n_loci} {'estimation' if estimation else 'validation'} loci")


def _check_strands(counts: Mapping[str, M0Counts], limit: float) -> None:
    """Stop if too many rows of a trait match the reference on the other strand only."""
    over = {
        name: found
        for name, found in counts.items()
        if too_many_strand_flipped(found.strand_flipped, found.rows_kept, limit)
    }
    if not over:
        return
    for name, found in over.items():
        typer.echo(
            f"{name}: {_percent(found.strand_flipped, found.rows_kept)} of the kept rows "
            "are strand_flipped",
            err=True,
        )
    _fail(
        f"more than --max-strand-flipped ({limit:g}) of the kept rows match the reference "
        "on the other strand only: the positions are on another genome build than stated, "
        "or the position or allele columns are the wrong ones. A file that really reports "
        "alleles on mixed strands needs the option raised. Nothing was estimated",
        1,
    )


def _fraction(value: float) -> float:
    if not 0 <= value <= 1:  # also true of nan
        # Not typer.BadParameter: Typer boxes and colours that, unlike the other errors here.
        _fail(f"--max-strand-flipped: a number from 0 to 1 is needed, not {value:g}", 2)
    return value


@panel_app.command("fit")
def panel_fit(
    traits: Annotated[Path, typer.Option(metavar="TSV", help="Table of the panel traits.")],
    sumstats_dir: Annotated[
        Path,
        typer.Option(
            metavar="DIR",
            help="One file <trait_id>.* per trait, with an optional <trait_id>.yaml "
            "that names its columns and may state its build.",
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
        Path | None,
        typer.Option(metavar="FILE", help="hg19 to hg38 chain file; needed if a file is on hg19."),
    ] = None,
    max_strand_flipped: Annotated[
        float,
        typer.Option(
            metavar="FRACTION",
            callback=_fraction,
            help="Stop if a larger share of a trait's kept rows matches the reference on "
            "the other strand only, the sign of a wrong build or column; 1 turns it off.",
        ),
    ] = 0.05,
) -> None:
    """Estimate the local prior weights from a panel of GWAS."""
    # Imported here so that the other commands do not load the estimation.
    from epispectra.panel.fit import (
        build_trait_batch,
        fit_panel,
        validation_table,
    )
    from epispectra.panel.report import write_panel_outputs
    from epispectra.panel.traits import (
        EST_CHROMS,
        VAL_CHROMS,
        check_panel_conditions,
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
        files, columns, file_builds = _panel_files(panel, sumstats_dir)
        on_file = {t.trait_id: file_builds.get(t.trait_id, t.build) for t in panel}
        if lifter is None and "hg19" in on_file.values():
            raise ValueError("--chain is required: the panel has hg19 summary statistics")
        out.mkdir(parents=True, exist_ok=True)
    except Exception as error:  # whatever a reader raises, the input is at fault
        _fail(f"{type(error).__name__}: {error}", 2)

    counts: dict[str, M0Counts] = {}  # the same for both sets of chromosomes

    def build(chroms: tuple[str, ...]) -> dict[str, LocusBatch]:
        found: dict[str, LocusBatch] = {}
        for trait in panel:  # one at a time, which bounds the memory
            name = trait.trait_id
            try:
                built = build_trait_batch(
                    dataclasses.replace(trait, build=on_file[name]),
                    files[name],
                    annotations,
                    reference,
                    lifter,
                    windows,
                    chroms,
                    columns=columns[name],
                )
                found[name], counts[name] = built.batch, built.counts
            except (ValueError, OSError, EOFError, BundleError, PolarsError) as error:
                _fail(f"trait {name}: {type(error).__name__}: {error}", 2)
            except Exception as error:
                _fail(f"trait {name}: {type(error).__name__}: {error}", 1)
            _report_trait(name, counts[name], found[name].n_loci, chroms == EST_CHROMS)
        return found

    estimation = build(EST_CHROMS)
    _check_strands(counts, max_strand_flipped)
    try:
        violations = check_panel_conditions(
            panel,
            {name: batch.n_loci for name, batch in estimation.items()},
            dict(groups.select("group", "family").iter_rows()),
            reference_trait,
        )
        if violations:
            typer.echo("\n".join(violations), err=True)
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
            file_builds=file_builds,
            traits_file=traits,
            m0_counts=counts,
        )
    except typer.Exit:
        raise
    except Exception as error:  # typer would print a traceback with local variables
        _fail(f"{type(error).__name__}: {error}", 1)
    typer.echo(str(out))
