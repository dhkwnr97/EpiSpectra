"""The context that every stage receives, and the runner that chains the stages.

The stage modules import ``RunContext`` from here, so this module imports them only when
the stage tables are first used. ``STAGE_FUNCS``, ``STAGE_SECTIONS`` and ``STAGE_INPUTS``
are module attributes all the same; ``_stage_tables`` is where a stage is registered.
"""

import hashlib
import json
import logging
import math
import os
import re
import sys
import time
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import contextmanager, nullcontext, suppress
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from functools import cache
from pathlib import Path
from typing import Any, NamedTuple, cast

import polars as pl
import yaml
from polars.exceptions import PolarsError

from epispectra.bundle import Bundle, BundleError, verify_bundle
from epispectra.config import Config, config_hash, load_config, resolved_yaml
from epispectra.provenance import (
    API_KEY_ENV,
    RedactingFormatter,
    StageRecord,
    build_manifest,
    make_run_id,
    peak_rss_mb,
    sha256_file,
    stage_is_fresh,
    write_stage_record,
)
from epispectra.schemas import (
    M1_LOCI,
    M1_VARIANTS,
    atomic_path,
    validate_columns,
    write_parquet_atomic,
)

STAGES: tuple[str, ...] = (
    "m0",
    "m1_bf",
    "m3",
    "m4",
    "m1_pass1",
    "m2_lookup",
    "m5",
    "m2_motifs",
    "m2_live",
    "m6",
)
_RESOLVED_CONFIG = "config.resolved.yaml"
_MANIFEST = "manifest.json"
_LAST_DRY_RUN_STAGE = "m1_pass1"
# Lookups per second, for the time estimate of a dry run.
_FAST_RATE = 20.0
_SLOW_RATE = 1.5
# In ``runtime.cache_dir``: the lookups per second that ``doctor`` measured, used
# instead of the two rates above.
THROUGHPUT_FILE = "throughput.json"


class UsageError(ValueError):
    """The run cannot start: a wrong stage name, a missing input file or an unusable bundle."""


@dataclass
class RunContext:
    """Config, run directory and log of one run.

    ``name`` in the methods is a file name inside the run directory, with its suffix.
    ``written`` collects the names given to the write methods, so that the pipeline can
    remove the files of a stage that fails.
    """

    cfg: Config
    run_dir: Path
    log: logging.Logger
    secrets: tuple[str, ...] = ()
    dry_run: bool = False
    written: list[str] = field(default_factory=list[str])

    def path(self, name: str) -> Path:
        return self.run_dir / name

    def read(self, name: str, required: Sequence[str]) -> pl.DataFrame:
        """Read a parquet table and check that it has the ``required`` columns."""
        df = pl.read_parquet(self.path(name), glob=False)
        validate_columns(df, required, name)
        return df

    def write(self, name: str, df: pl.DataFrame, required: Sequence[str]) -> None:
        """Check the ``required`` columns, then write the table atomically."""
        validate_columns(df, required, name)
        self.written.append(name)
        write_parquet_atomic(df, self.path(name))

    def write_json(self, name: str, obj: Mapping[str, Any]) -> None:
        """Write ``obj`` as JSON atomically; NaN and infinities are an error."""
        self.write_text(name, json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n")

    def write_text(self, name: str, text: str) -> None:
        """Write ``text`` atomically, as UTF-8 with ``\\n`` line ends."""
        self.written.append(name)
        with atomic_path(self.path(name)) as temporary:
            temporary.write_text(text, encoding="utf-8", newline="\n")

    def read_json(self, name: str) -> dict[str, Any]:
        """The object in a JSON file of the run directory."""
        data: object = json.loads(self.path(name).read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"{name} does not hold a JSON object")
        return cast(dict[str, Any], data)


_StageFunc = Callable[[RunContext], StageRecord]
_InputsFunc = Callable[[RunContext], dict[str, Path]]
# Optional hook of a stage module: the reason to run an up-to-date stage again, or None.
_StaleFunc = Callable[[RunContext], str | None]

# The registered stages by name; see ``__getattr__``. A later stage may be in ``STAGES`` only.
STAGE_FUNCS: dict[str, _StageFunc]
STAGE_SECTIONS: dict[str, tuple[str, ...]]  # the sections in the config hash of the stage
STAGE_INPUTS: dict[str, _InputsFunc]  # the files that the stage reads, by name
STAGE_STALE: dict[str, _StaleFunc]  # the optional ``stale`` hooks, by stage name


class _StageTables(NamedTuple):
    funcs: dict[str, _StageFunc]
    sections: dict[str, tuple[str, ...]]
    inputs: dict[str, _InputsFunc]
    stale: dict[str, _StaleFunc]


@cache
def _stage_tables() -> _StageTables:
    """The stages of this version: name, run function, config sections, input files."""
    from epispectra.m0 import harmonize
    from epispectra.m1 import finemap
    from epispectra.m2 import lookup, motifs, tier2
    from epispectra.m3 import context
    from epispectra.m4 import links
    from epispectra.m5 import integrate
    from epispectra.m6 import cards

    table: tuple[tuple[str, _StageFunc, tuple[str, ...], _InputsFunc], ...] = (
        ("m0", harmonize.run, harmonize.SECTIONS, harmonize.inputs),
        ("m1_bf", finemap.run_bf, finemap.SECTIONS, finemap.inputs),
        ("m3", context.run, context.SECTIONS, context.inputs),
        ("m4", links.run, links.SECTIONS, links.inputs),
        ("m1_pass1", finemap.run_pass1, finemap.PASS1_SECTIONS, finemap.pass1_inputs),
        ("m2_lookup", lookup.run, lookup.SECTIONS, lookup.inputs),
        ("m5", integrate.run, integrate.SECTIONS, integrate.inputs),
        ("m2_motifs", motifs.run, motifs.SECTIONS, motifs.inputs),
        ("m2_live", tier2.run, tier2.SECTIONS, tier2.inputs),
        ("m6", cards.run, cards.SECTIONS, cards.inputs),
    )
    return _StageTables(
        funcs={name: run for name, run, _, _ in table},
        sections={name: sections for name, _, sections, _ in table},
        inputs={name: inputs for name, _, _, inputs in table},
        stale={"m2_live": tier2.stale},
    )


def __getattr__(name: str) -> object:
    """The stage tables as module attributes, filled on first use."""
    if name == "STAGE_FUNCS":
        return _stage_tables().funcs
    if name == "STAGE_SECTIONS":
        return _stage_tables().sections
    if name == "STAGE_INPUTS":
        return _stage_tables().inputs
    if name == "STAGE_STALE":
        return _stage_tables().stale
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def run_pipeline(
    cfg: Config,
    stages: Sequence[str] | None = None,
    resume: bool = False,
    dry_run: bool = False,
) -> Path:
    """Run the stages in pipeline order and return the run directory.

    ``stages`` restricts the run to the named stages. ``resume`` continues the latest run
    of the same config and input, skipping every stage that is up to date; without it the
    run gets a new directory. ``dry_run`` stops after pass 1 and needs no backend.

    ``UsageError`` is raised before anything is written. An exception of a stage is
    recorded in its stage record and in the manifest, and raised again.
    """
    selected = _select_stages(stages, dry_run)
    bundle_info = _check_inputs(cfg, dry_run)
    # Imported here: the stage modules import this one.
    from epispectra.m2 import lookup

    earlier = _find_run_dir(cfg) if resume else None
    if dry_run:
        _check_dry_run_stages(selected, earlier)
    # A finished lookup stage is skipped, which needs neither a key nor the network.
    if not dry_run and not (earlier and _has_finished(earlier, lookup.STAGE)):
        lookup.make_backend(cfg)  # a UsageError for a backend that cannot be had
    run_dir = earlier or _make_run_dir(cfg)
    key = os.environ.get(API_KEY_ENV)
    secrets = (key,) if key else ()
    with _run_log(run_dir, secrets) as log:
        ctx = RunContext(cfg, run_dir, log, secrets, dry_run)
        log.info("run %s %s", run_dir.name, "resumed" if resume else "started")
        try:
            with atomic_path(ctx.path(_RESOLVED_CONFIG)) as temporary:
                temporary.write_text(resolved_yaml(cfg), encoding="utf-8", newline="\n")
            for name in selected:
                _run_stage(ctx, name, resume)
        finally:
            _write_manifest(ctx, bundle_info)
        log.info("run %s finished", run_dir.name)
    return run_dir


def _write_manifest(ctx: RunContext, known: Mapping[str, object]) -> None:
    """Write ``manifest.json`` from the stage records; ``known`` holds further entries."""
    from epispectra.m2 import lookup

    extra = {"n_loci": _count_loci(ctx.run_dir), **known}
    extra["backend"] = lookup.manifest_block(ctx.run_dir, ctx.cfg)
    ctx.write_json(_MANIFEST, build_manifest(ctx.run_dir, ctx.cfg, extra))


def _recorded_inputs(ctx: RunContext) -> dict[str, object]:
    """The manifest entries of the input file and the bundle, as the run recorded them.

    Both may have changed or gone since. They are those of the present manifest; without a
    readable one the input hash is that of ``m0`` and the bundle version that of ``m5``.
    """
    known: dict[str, object] = {
        "input": {"sha256": ctx.read_json("stages/m0.json")["input_hashes"]["sumstats"]},
        "bundle_version": ctx.read_json("m5_theta.json")["bundle_version"],
    }
    names = ("input", "bundle_version", "bundle_doi", "theta_frozen_version")
    with suppress(OSError, ValueError, KeyError, TypeError):
        manifest = ctx.read_json(_MANIFEST)
        known |= {name: manifest[name] for name in names}
    return known


def rebuild_reports(run_dir: Path) -> None:
    """Run only ``m6`` again, from the stage outputs that ``run_dir`` holds.

    The config is ``config.resolved.yaml`` of the run. Only the outputs of ``m6``, its stage
    record and the manifest change; the log of the run stays as it is. The reports need
    neither the input file nor the bundle.

    ``UsageError`` is raised before anything is written or removed if the directory, the
    config or a file that the stage reads is missing or cannot be read.
    """
    if not run_dir.is_dir():
        raise UsageError(f"no such run directory: {run_dir}")
    try:
        cfg = load_config(run_dir / _RESOLVED_CONFIG)
    except (OSError, ValueError, yaml.YAMLError) as error:
        raise UsageError(f"{run_dir}: cannot read {_RESOLVED_CONFIG}: {error}") from error
    # Imported here: the stage modules import this one.
    from epispectra.m6 import cards

    with _run_log(run_dir, (), to_file=False) as log:
        ctx = RunContext(cfg, run_dir, log)
        missing = [
            path.relative_to(run_dir).as_posix()
            for path in cards.inputs(ctx).values()
            if not path.is_file()
        ]
        if missing:
            raise UsageError(f"{run_dir} lacks what a report is made from: {', '.join(missing)}")
        try:
            cards.load_inputs(ctx)
            known = _recorded_inputs(ctx)
        except (OSError, ValueError, KeyError, PolarsError) as error:
            raise UsageError(f"{run_dir}: cannot read a stage output: {error}") from error
        try:
            _run_stage(ctx, cards.STAGE, resume=False)
        finally:
            _write_manifest(ctx, known)


def dry_run_report(ctx: RunContext) -> dict[str, Any]:
    """The size of the run after pass 1, with the time that its lookups would take."""
    n_loci = ctx.read("m1_loci.parquet", M1_LOCI).height
    variants = ctx.read("m1_variants.parquet", M1_VARIANTS)
    n_candidates = int(variants["is_candidate"].sum())
    lookups = 0 if ctx.cfg.sequence.backend == "none" else n_candidates
    measured = _measured_rate(ctx.cfg.runtime.cache_dir)
    report: dict[str, Any] = {
        "n_loci": n_loci,
        "n_window_variants": variants.height,
        "n_candidates": n_candidates,
        "expected_lookups": lookups,
        "hours_low": lookups / (measured or _FAST_RATE) / 3600,
        "hours_high": lookups / (measured or _SLOW_RATE) / 3600,
    }
    ld_dir = ctx.cfg.finemap.ld_dir
    if ctx.cfg.finemap.method == "susie_rss" and ld_dir is not None:
        report["ld_files"] = _ld_files(ld_dir, ctx.read("m1_loci.parquet", M1_LOCI))
    return report


def _ld_files(ld_dir: Path, loci: pl.DataFrame) -> list[dict[str, Any]]:
    """Of each locus, its BED interval, where its LD matrix is looked for and whether it is there."""
    return [
        {
            "locus_id": locus_id,
            "chrom": chrom,
            "start": start,
            "end": end,
            "path": (ld_dir / f"{locus_id}.npz").as_posix(),
            "exists": (ld_dir / f"{locus_id}.npz").is_file(),
        }
        for locus_id, chrom, start, end in loci.select("locus_id", "chrom", "start", "end").iter_rows()
    ]


def _measured_rate(cache_dir: Path) -> float | None:
    """The rate in ``THROUGHPUT_FILE``; None without a file that holds a positive number."""
    try:
        data: object = json.loads((cache_dir / THROUGHPUT_FILE).read_text(encoding="utf-8"))
        rate = cast(dict[str, object], data)["variants_per_second"]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    # type(), not isinstance(): true is an int to Python.
    if type(rate) not in (int, float):
        return None
    number = float(cast(float, rate))
    return number if math.isfinite(number) and number > 0 else None


def _has_finished(run_dir: Path, stage: str) -> bool:
    """Whether the run directory records that the stage succeeded."""
    try:
        record = json.loads((run_dir / "stages" / f"{stage}.json").read_text(encoding="utf-8"))
        return record["status"] == "ok"
    except (OSError, ValueError, KeyError, TypeError):
        return False


def _select_stages(stages: Sequence[str] | None, dry_run: bool) -> list[str]:
    """The stages to run, in pipeline order."""
    unknown = sorted(set(stages or ()) - set(STAGES))
    if unknown:
        raise UsageError(f"unknown stage {', '.join(unknown)}; stages: {', '.join(STAGES)}")
    last = _LAST_DRY_RUN_STAGE if dry_run else STAGES[-1]
    possible = STAGES[: STAGES.index(last) + 1]
    return [name for name in possible if stages is None or name in stages]


def _has_outputs(run_dir: Path, stage: str) -> bool:
    """Whether the stage succeeded in the run directory and its files are still there."""
    if not _has_finished(run_dir, stage):
        return False
    record = json.loads((run_dir / "stages" / f"{stage}.json").read_text(encoding="utf-8"))
    return all((run_dir / name).is_file() for name in record.get("outputs", ()))


def _check_dry_run_stages(selected: Sequence[str], run_dir: Path | None) -> None:
    """A ``UsageError`` if ``selected`` cannot end in the dry-run report.

    The report is made from the outputs of ``m1_pass1``, and a stage needs those before it.
    """
    last = _LAST_DRY_RUN_STAGE

    def there(name: str) -> bool:
        return run_dir is not None and _has_outputs(run_dir, name)

    if last not in selected and there(last):
        return
    missing = [
        name
        for name in STAGES[: STAGES.index(last) + 1]
        if name not in selected and not there(name)
    ]
    if missing:
        raise UsageError(
            f"--dry-run reports on the outputs of stage {last}, for which this run also needs "
            f"{', '.join(missing)}: add them to --stage, or leave --stage out"
        )


def _check_susie(cfg: Config, dry_run: bool) -> None:
    """What the ``susie_rss`` path needs of the config. A dry run needs no LD files yet."""
    if cfg.prior.mode == "eb":
        raise UsageError(
            'prior.mode "eb" cannot be used with finemap.method "susie_rss": eb estimates the '
            "weights from single-signal marginal likelihoods"
        )
    ld_dir = cfg.finemap.ld_dir
    if ld_dir is None:
        raise UsageError('finemap.ld_dir: finemap.method "susie_rss" needs it')
    if not dry_run and not ld_dir.is_dir():
        raise UsageError(f"finemap.ld_dir: no such directory: {ld_dir}")


def _check_inputs(cfg: Config, dry_run: bool) -> dict[str, object]:
    """Check what the run reads before any work; return the manifest entries of the bundle."""
    files = {"input.sumstats": cfg.input.sumstats, "reference.genome": cfg.reference.genome}
    if cfg.input.build == "hg19" and cfg.reference.chain is not None:
        files["reference.chain"] = cfg.reference.chain
    for key, path in files.items():
        if not path.is_file():
            raise UsageError(f"{key}: no such file: {path}")
    if cfg.finemap.method == "susie_rss":
        _check_susie(cfg, dry_run)
    # Imported here: the panel estimation, which imports this module, must not load M2.
    from epispectra.m2.transform import load_ag_transform

    root = cfg.reference.bundle
    problems = verify_bundle(root, checksums=False)
    if problems:
        raise UsageError(f"reference.bundle: {root}: {'; '.join(problems)}")
    try:
        bundle = Bundle(root)
        if cfg.context.groups != "auto":
            bundle.resolve_groups(cfg.context.groups)
        theta = bundle.theta_frozen()
        # Only the lookups need it, so a bundle in general may lack it.
        if cfg.sequence.backend != "none":
            load_ag_transform(bundle)
    except BundleError as error:
        raise UsageError(f"reference.bundle: {error}") from error
    return {
        "bundle_version": bundle.version,
        "bundle_doi": bundle.doi,
        "theta_frozen_version": theta.version,
    }


def _run_hashes(cfg: Config) -> tuple[str, str]:
    """The config and input hash of the run id.

    Of the ``runtime`` section only the seed counts, because the others do not change a
    result: a run can be resumed with another thread count.
    """
    sections = [name for name in type(cfg).model_fields if name != "runtime"]
    text = f"{config_hash(cfg, sections)}:{cfg.runtime.seed}"
    return hashlib.sha256(text.encode()).hexdigest(), sha256_file(cfg.input.sumstats)


def _make_run_dir(cfg: Config) -> Path:
    """A new run directory, named after the first free second from now on."""
    cfg_hash, input_hash = _run_hashes(cfg)
    cfg.runtime.out_dir.mkdir(parents=True, exist_ok=True)
    started = datetime.now(UTC)
    while True:
        run_dir = cfg.runtime.out_dir / make_run_id(started, cfg_hash, input_hash)
        try:
            run_dir.mkdir()
        except FileExistsError:
            started += timedelta(seconds=1)
        else:
            return run_dir


def _find_run_dir(cfg: Config) -> Path:
    """The latest run directory of this config and input."""
    digest = make_run_id(datetime.now(UTC), *_run_hashes(cfg)).rpartition("_")[2]
    out_dir = cfg.runtime.out_dir
    names = [
        path.name
        for path in (out_dir.iterdir() if out_dir.is_dir() else ())
        if re.fullmatch(rf"\d{{8}}T\d{{6}}Z_{digest}", path.name) and path.is_dir()
    ]
    if not names:
        raise FileNotFoundError(
            f"nothing to resume: {out_dir} holds no earlier run of this config and input"
        )
    return out_dir / max(names)


@contextmanager
def _run_log(
    run_dir: Path, secrets: Sequence[str], *, to_file: bool = True
) -> Generator[logging.Logger]:
    """The logger of one run, redacted: stderr and, with ``to_file``, ``logs/run.log``."""
    formatter = RedactingFormatter("%(asctime)s UTC %(levelname)s %(message)s", secrets)
    formatter.converter = time.gmtime
    # Made directly, so that no logger of an earlier run stays in the logging registry.
    log = logging.Logger(f"epispectra.run.{run_dir.name}", logging.INFO)
    path = run_dir / "logs" / "run.log"
    if to_file:
        path.parent.mkdir(exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") if to_file else nullcontext() as file:
        for stream in (sys.stderr,) if file is None else (file, sys.stderr):
            handler = logging.StreamHandler(stream)
            handler.setFormatter(formatter)
            log.addHandler(handler)
        try:
            yield log
        finally:
            for handler in list(log.handlers):
                log.removeHandler(handler)
                handler.close()


def _run_stage(ctx: RunContext, name: str, resume: bool) -> None:
    """Run one stage and write its record, unless it is up to date or not registered."""
    tables = _stage_tables()
    if name not in tables.funcs:
        ctx.log.info("%s: skipped, not available in this version", name)
        return
    stage_hash = config_hash(ctx.cfg, tables.sections[name])
    # A new run directory holds no record, so the inputs need no hashing there.
    if resume and stage_is_fresh(ctx.run_dir, name, _input_hashes(ctx, name), stage_hash):
        # A hook may ask for a rerun of a stage that is up to date by its files.
        hook = tables.stale.get(name)
        reason = hook(ctx) if hook is not None else None
        if reason is None:
            ctx.log.info("%s: skipped, up to date", name)
            return
        ctx.log.info("%s: run again, %s", name, reason)
    _discard_stage(ctx.run_dir, name)
    ctx.written.clear()
    ctx.log.info("%s: started", name)
    started = datetime.now(UTC)
    try:
        record = tables.funcs[name](ctx)
        write_stage_record(ctx.run_dir, record)
    except BaseException as error:  # also an interrupted stage must not look complete
        finished = datetime.now(UTC)
        ctx.log.exception("%s: failed", name)
        for file_name in ctx.written:
            ctx.path(file_name).unlink(missing_ok=True)
        failed = StageRecord(
            stage=name,
            status="failed",
            input_hashes=_input_hashes(ctx, name),
            config_hash=stage_hash,
            outputs={},
            rows={},
            started=started.isoformat(),
            finished=finished.isoformat(),
            seconds=max(0.0, (finished - started).total_seconds()),
            max_rss_mb=peak_rss_mb(),
            warnings=[f"{type(error).__name__}: {error}"],  # redacted when written
        )
        write_stage_record(ctx.run_dir, failed)
        raise
    ctx.log.info("%s: finished in %.1f s", name, record.seconds)


def _input_hashes(ctx: RunContext, name: str) -> dict[str, str]:
    """The hashes of the input files of a stage, without those that cannot be read.

    The record of a stage that succeeded holds every input, so a missing file makes the
    stage not fresh.
    """
    hashes: dict[str, str] = {}
    for key, path in _stage_tables().inputs[name](ctx).items():
        with suppress(OSError):
            hashes[key] = sha256_file(path)
    return hashes


def _discard_stage(run_dir: Path, name: str) -> None:
    """Remove the record and the outputs of an earlier run of the stage."""
    path = run_dir / "stages" / f"{name}.json"
    try:
        outputs = list(json.loads(path.read_text(encoding="utf-8"))["outputs"])
    except (OSError, ValueError, KeyError, TypeError):  # no record, or not a readable one
        outputs = []
    for output in outputs:
        (run_dir / output).unlink(missing_ok=True)
    path.unlink(missing_ok=True)


def _count_loci(run_dir: Path) -> int:
    """The number of kept loci as far as the run has determined it."""
    loci, definitions = run_dir / "m1_loci.parquet", run_dir / "m1_loci_def.parquet"
    if loci.is_file():
        return pl.read_parquet(loci, glob=False).height
    if definitions.is_file():
        kept = pl.read_parquet(definitions, glob=False).filter(pl.col("status") == "kept")
        return kept.height
    return 0
