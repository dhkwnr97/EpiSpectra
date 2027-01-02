"""Validation (M7): the spec file, the pre-registration record and the run of the items.

A new item is an entry of ``ITEMS`` with its input section in ``ValidationSpec``. Every
input it reads goes through the ``InputLoader`` that it is given.
"""

import hashlib
import importlib
import json
import os
import re
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Self

import polars as pl
import yaml
from polars.exceptions import PolarsError
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, field_validator

from epispectra.bundle import Bundle, BundleError, verify_bundle
from epispectra.config import Config, load_config
from epispectra.core.theta import Theta, load_theta_frozen, prespecified_theta
from epispectra.m2 import lookup
from epispectra.m2.lookup import run_transform
from epispectra.m2.transform import load_ag_transform
from epispectra.pipeline import UsageError
from epispectra.provenance import scrub, shown_path
from epispectra.validate.controls import load_expected, run_v5
from epispectra.validate.mloglik import read_run_record, run_v6
from epispectra.validate.mpra import load_mpra, run_v4
from epispectra.validate.replication import POOLED, run_v3
from epispectra.validate.report import (
    HEADER_SECTION,
    HOLDOUT_LOG,
    InputLoader,
    ItemResult,
    is_holdout,
    write_validation_report,
)
from epispectra.validate.sim import run_v2
from epispectra.validate.traitgym import check_traitgym_columns, run_v1

KNOWN_ITEMS = ("v1", "v2", "v3", "v4", "v5", "v6")
VIOLATED = "pre-registration violated"
_HASH = re.compile(r"(?<![0-9a-fA-F])[0-9a-fA-F]{64}(?![0-9a-fA-F])")


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class PreRegistrationSpec(_Section):
    record: Path  # its format is described in design/v2/validation/validate.yaml
    theta_frozen: Path
    ag_transform: Path


class V1Spec(_Section):
    traitgym: Path  # complex_traits_matched_9/test.parquet of songlab/TraitGym
    config: Path  # a run config: bundle, sequence backend, ag_source and cache


class V2Spec(_Section):
    windows: Path  # directory of the window .npz files


class PairSpec(_Section):
    name: str
    run_a: str  # the directory of a finished run of one cohort
    run_b: str  # the same of the other cohort


class V3Spec(_Section):
    pairs: list[PairSpec] = Field(min_length=1)

    @field_validator("pairs")
    @classmethod
    def _check_names(cls, value: list[PairSpec]) -> list[PairSpec]:
        names = [pair.name for pair in value]
        if len(set(names)) != len(names) or POOLED in names:
            raise ValueError(f'the names of the pairs must differ and none may be "{POOLED}"')
        return value


class MpraColumns(_Section):
    """The names in the MPRA file, where they differ from these."""

    variant_id: str | None = None
    chrom: str | None = None
    pos: str | None = None
    ref: str | None = None
    alt: str | None = None
    emvar: str | None = None
    cell_type: str | None = None


class V4Spec(_Section):
    mpra: Path  # TSV (plain or gzip) or parquet, prepared by the owner
    columns: MpraColumns = MpraColumns()
    cell_types: list[str] | None = Field(default=None, min_length=1)
    runs: list[Path] = Field(min_length=1)

    @field_validator("runs")
    @classmethod
    def _check_runs(cls, value: list[Path]) -> list[Path]:
        if len(set(value)) != len(value):
            raise ValueError("a run is listed twice")
        return value


class V5Spec(_Section):
    expected: Path  # design/v2/validation/v5_expected.yaml
    runs: dict[str, Path]  # name of a control: the directory of its run


class V6Spec(_Section):
    run_dir: Path  # a finished run


class ValidationSpec(_Section):
    """The YAML file of ``--spec``. Relative paths are read from the current directory."""

    _directory: Path = PrivateAttr(default=Path())

    @property
    def directory(self) -> Path:
        """The directory of the file, which the report writes paths relative to."""
        return self._directory

    pre_registration: PreRegistrationSpec
    v1: V1Spec | None = None
    v2: V2Spec | None = None
    v3: V3Spec | None = None
    v4: V4Spec | None = None
    v5: V5Spec | None = None
    v6: V6Spec | None = None

    @classmethod
    def from_file(cls, path: Path) -> Self:
        spec = cls.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
        spec._directory = path.parent
        return spec


@dataclass(frozen=True)
class Item:
    # Of the spec and whether the hold-out is asked for. Raises UsageError; reads no row of an
    # input, because it runs before a use of the hold-out is recorded.
    check: Callable[[ValidationSpec, bool], None]
    run: Callable[[ValidationSpec, InputLoader, Theta], ItemResult]
    reads_holdout: bool  # whether ``--holdout`` changes what the item reads


def _bundle_notes(item: str, bundle: Path, paths: PreRegistrationSpec) -> dict[str, str]:
    """Require that the bundle's frozen files are those named under ``pre_registration``.

    Their line endings do not count. A difference is a ``UsageError``. A named file that
    does not exist, as before it is pre-registered, is noted.
    """
    notes: dict[str, str] = {}
    for name, named in (
        ("ag_transform.json", paths.ag_transform),
        ("theta_frozen.json", paths.theta_frozen),
    ):
        expected = _file_hash(named)
        if expected is None:
            notes[f"{name} of the bundle"] = "no pre-registered file to compare with"
            continue
        if name == "theta_frozen.json" and not (bundle / name).is_file():
            continue  # a bundle may lack the weights
        if _file_hash(bundle / name) != expected:
            raise UsageError(
                f"{item}: {name} of the bundle differs from the file named under pre_registration"
            )
    return notes


def _check_v1(spec: ValidationSpec, holdout: bool) -> None:
    if spec.v1 is None:
        raise UsageError("v1: the spec file has no section v1")
    if not spec.v1.traitgym.is_file():
        raise UsageError(f"v1: no such TraitGym file: {spec.v1.traitgym}")
    try:
        cfg = load_config(spec.v1.config)
        root = cfg.reference.bundle
        problems = verify_bundle(root, checksums=False)
        if problems:
            raise UsageError(f"v1: reference.bundle: {root}: {'; '.join(problems)}")
        _bundle_notes("v1", root, spec.pre_registration)
        bundle = Bundle(root)
        if cfg.sequence.backend != "none":
            run_transform(load_ag_transform(bundle), cfg.prior.ag_source, 1)
    except UsageError:
        raise
    except (OSError, ValueError, yaml.YAMLError, BundleError) as error:
        raise UsageError(f"v1: run config {spec.v1.config}: {error}") from None
    try:
        check_traitgym_columns(spec.v1.traitgym)
    except (OSError, ValueError, PolarsError) as error:
        raise UsageError(f"v1: {spec.v1.traitgym}: {error}") from None
    if holdout:  # without scores a use of the hold-out would be spent for nothing
        try:
            backend = lookup.make_backend(cfg)  # nothing is sent to a service
        except UsageError as error:
            raise UsageError(f"v1: --holdout needs a sequence backend ({error})") from None
        if backend is None:
            raise UsageError('v1: --holdout needs a sequence backend (sequence.backend is "none")')


def _run_v1(spec: ValidationSpec, loader: InputLoader, theta: Theta) -> ItemResult:
    assert spec.v1 is not None  # _check_v1
    bundle = load_config(spec.v1.config).reference.bundle
    notes = _bundle_notes("v1", bundle, spec.pre_registration)
    return run_v1(spec.v1.traitgym, spec.v1.config, loader, theta, notes)


_RUN_FILES = (
    "config.resolved.yaml",
    "m1_variants.parquet",
    "m1_loci.parquet",
    "m3_context.parquet",
    "m4_variant.parquet",
    "m5_loci.parquet",
    "m5_theta.json",
)


def _compare_run_bundle(
    spec: ValidationSpec, run_dir: Path, item: str = "v6"
) -> dict[str, str]:
    """``_bundle_notes`` for the bundle that the config of the run names, if it is there."""
    bundle = load_config(run_dir / "config.resolved.yaml").reference.bundle
    if not bundle.is_dir():
        return {
            "bundle of the run": "the bundle of the run could not be compared with the "
            "pre-registered files"
        }
    return _bundle_notes(item, bundle, spec.pre_registration)


def _bundle_result(spec: ValidationSpec, run_dir: Path, item: str) -> str:
    """The note of the comparison of the run's bundle with the pre-registered files.

    A difference is a ``UsageError``.
    """
    found = _compare_run_bundle(spec, run_dir, item)
    text = "; ".join(f"{key}: {value}" for key, value in found.items())
    return text or "its frozen files are the pre-registered ones"


def _require_run(item: str, run_dir: Path, names: tuple[str, ...]) -> Config:
    """The resolved config of a run that has the files ``names``."""
    if not run_dir.is_dir():
        raise UsageError(f"{item}: no such run directory: {run_dir}")
    missing = [n for n in ("config.resolved.yaml", *names) if not (run_dir / n).is_file()]
    if missing:
        raise UsageError(f"{item}: {run_dir} lacks {', '.join(missing)}")
    try:
        return load_config(run_dir / "config.resolved.yaml")
    except (OSError, ValueError, yaml.YAMLError) as error:
        raise UsageError(f"{item}: {run_dir}: cannot read config.resolved.yaml: {error}") from None


_WINDOW_FILES = ("m1_variants.parquet", "m1_loci.parquet", "m5_posterior.parquet")


def _input_hash(run_dir: Path) -> str:
    """The SHA-256 of the summary statistics of a run, as the record of stage m0 holds it."""
    try:
        record = json.loads((run_dir / "stages/m0.json").read_text(encoding="utf-8"))
        digest = record["input_hashes"]["sumstats"]
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise UsageError(
            f"v3: {run_dir}: cannot read the input of the run from stages/m0.json: "
            f"{type(error).__name__}"
        ) from None
    if not isinstance(digest, str) or not digest:
        raise UsageError(f"v3: {run_dir}: stages/m0.json records no input")
    return digest


def _check_v3(spec: ValidationSpec, holdout: bool) -> None:
    if spec.v3 is None:
        raise UsageError("v3: the spec file has no section v3")
    seen: list[tuple[Path, str]] = []  # the run directories of the earlier pairs
    for pair in spec.v3.pairs:
        settings: list[tuple[str, str, object]] = []
        directories = (Path(pair.run_a), Path(pair.run_b))
        inputs: list[str] = []
        for run_dir in directories:
            cfg = _require_run(
                "v3",
                run_dir,
                ("m0_variants.parquet", *_WINDOW_FILES, "m5_theta.json", "stages/m0.json"),
            )
            if cfg.finemap.credible_level != 0.95:
                raise UsageError(f"v3: {run_dir}: finemap.credible_level must be 0.95")
            try:
                weights = read_run_record(run_dir)["theta"]
            except (OSError, ValueError, KeyError) as error:
                raise UsageError(f"v3: {run_dir}: cannot read m5_theta.json: {error}") from None
            settings.append((cfg.finemap.method, cfg.prior.mode, weights))
            inputs.append(_input_hash(run_dir))
            _compare_run_bundle(spec, run_dir, "v3")
        names = ("finemap.method", "prior.mode", "the prior weights")
        differ = [n for n, a, b in zip(names, *settings, strict=True) if a != b]
        if differ:
            raise UsageError(f"v3: the runs of pair {pair.name} differ in {', '.join(differ)}")
        # Ruling S25: nothing is replicated in itself, and no locus is counted twice.
        if os.path.samefile(*directories):
            raise UsageError(f"v3: the two runs of pair {pair.name} are the same directory")
        for run_dir in directories:
            for other, name in seen:
                if os.path.samefile(run_dir, other):
                    raise UsageError(f"v3: {run_dir} is in pair {name} and in pair {pair.name}")
        if inputs[0] == inputs[1]:
            raise UsageError(
                f"v3: the two runs of pair {pair.name} were made from the same summary statistics"
            )
        seen += [(run_dir, pair.name) for run_dir in directories]


def _run_v3(spec: ValidationSpec, loader: InputLoader, theta: Theta) -> ItemResult:
    assert spec.v3 is not None  # _check_v3
    notes: dict[str, str] = {}
    for pair in spec.v3.pairs:
        for side, written in (("run_a", pair.run_a), ("run_b", pair.run_b)):
            run_dir = Path(written)
            cfg = load_config(run_dir / "config.resolved.yaml")
            key = f"{pair.name} {side}"
            notes[f"{key}: directory"] = shown_path(run_dir, spec.directory)
            notes[f"{key}: input file"] = scrub(cfg.input.sumstats.name)
            notes[f"{key}: input SHA-256"] = _input_hash(run_dir)[:12]
            notes[f"{key}: prior.mode"] = cfg.prior.mode
            notes[f"{key}: backend"] = cfg.sequence.backend
            notes[f"{key}: bundle"] = _bundle_result(spec, run_dir, "v3")
    pairs = [(p.name, Path(p.run_a), Path(p.run_b)) for p in spec.v3.pairs]
    return run_v3(pairs, loader, notes)


def _check_v4(spec: ValidationSpec, holdout: bool) -> None:
    if spec.v4 is None:
        raise UsageError("v4: the spec file has no section v4")
    if not spec.v4.mpra.is_file():
        raise UsageError(f"v4: no such MPRA file: {spec.v4.mpra}")
    # The table is small: it is read whole, with the hold-out closed, so that nothing of it
    # can fail after a use of the hold-out is recorded.
    try:
        load_mpra(spec.v4.mpra, spec.v4.columns.model_dump(exclude_none=True), spec.v4.cell_types)
    except (OSError, ValueError, PolarsError) as error:
        raise UsageError(f"v4: {spec.v4.mpra}: {error}") from None
    for run_dir in spec.v4.runs:
        _require_run("v4", run_dir, _WINDOW_FILES)
        _bundle_result(spec, run_dir, "v4")


def _run_v4(spec: ValidationSpec, loader: InputLoader, theta: Theta) -> ItemResult:
    assert spec.v4 is not None  # _check_v4
    columns = spec.v4.columns.model_dump(exclude_none=True)
    notes = {
        f"run {i}: bundle": _bundle_result(spec, run_dir, "v4")
        for i, run_dir in enumerate(spec.v4.runs, 1)
    }
    return run_v4(spec.v4.mpra, columns, spec.v4.cell_types, spec.v4.runs, loader, notes)


def _check_v5(spec: ValidationSpec, holdout: bool) -> None:
    if spec.v5 is None:
        raise UsageError("v5: the spec file has no section v5")
    try:
        expected = load_expected(spec.v5.expected)
    except (OSError, ValueError, yaml.YAMLError) as error:
        raise UsageError(f"v5: {spec.v5.expected}: {error}") from None
    for entry in expected:
        for variant_id in (entry.variant_id, *entry.alternates):
            if is_holdout(variant_id.split(":")[0]):
                raise UsageError(
                    f"v5: {entry.name}: {variant_id} is on chr8 or chr22, which are held out"
                )
    names = {entry.name for entry in expected}
    if names != set(spec.v5.runs):
        raise UsageError(
            f"v5: runs must name one run for each of {', '.join(sorted(names))}, "
            f"not {', '.join(sorted(spec.v5.runs))}"
        )
    for run_dir in spec.v5.runs.values():  # stages/m6.json: the cards were written
        _require_run(
            "v5", run_dir, ("m0_variants.parquet", "m5_posterior.parquet", "stages/m6.json")
        )
        _bundle_result(spec, run_dir, "v5")


def _run_v5(spec: ValidationSpec, loader: InputLoader, theta: Theta) -> ItemResult:
    assert spec.v5 is not None  # _check_v5
    notes = {
        f"{name}: bundle": _bundle_result(spec, run_dir, "v5")
        for name, run_dir in spec.v5.runs.items()
    }
    return run_v5(load_expected(spec.v5.expected), spec.v5.runs, loader, notes)


def _check_v6(spec: ValidationSpec, holdout: bool) -> None:
    if spec.v6 is None:
        raise UsageError("v6: the spec file has no section v6")
    run_dir = spec.v6.run_dir
    if not run_dir.is_dir():
        raise UsageError(f"v6: no such run directory: {run_dir}")
    missing = [name for name in _RUN_FILES if not (run_dir / name).is_file()]
    if not missing:
        try:
            backend = load_config(run_dir / "config.resolved.yaml").sequence.backend
        except (OSError, ValueError, yaml.YAMLError) as error:
            raise UsageError(f"v6: {run_dir}: cannot read config.resolved.yaml: {error}") from None
        if backend != "none" and not (run_dir / "m2_variant.parquet").is_file():
            missing = ["m2_variant.parquet"]
    if missing:
        raise UsageError(f"v6: {run_dir} lacks {', '.join(missing)}")
    _compare_run_bundle(spec, run_dir)


def _run_v6(spec: ValidationSpec, loader: InputLoader, theta: Theta) -> ItemResult:
    assert spec.v6 is not None  # _check_v6
    notes = _compare_run_bundle(spec, spec.v6.run_dir)
    return run_v6(spec.v6.run_dir, loader, theta, notes)


def _check_v2(spec: ValidationSpec, holdout: bool) -> None:
    if spec.v2 is None:
        raise UsageError("v2: the spec file has no section v2")
    if not any(spec.v2.windows.glob("*.npz")):
        raise UsageError(f"v2: no .npz file in the windows directory {spec.v2.windows}")


def _run_v2(spec: ValidationSpec, loader: InputLoader, theta: Theta) -> ItemResult:
    assert spec.v2 is not None  # _check_v2
    return run_v2(spec.v2.windows, theta)  # reads no hold-out, whatever the loader allows


ITEMS: dict[str, Item] = {
    "v1": Item(_check_v1, _run_v1, reads_holdout=True),
    "v2": Item(_check_v2, _run_v2, reads_holdout=False),
    "v3": Item(_check_v3, _run_v3, reads_holdout=True),
    "v4": Item(_check_v4, _run_v4, reads_holdout=True),
    "v5": Item(_check_v5, _run_v5, reads_holdout=False),
    "v6": Item(_check_v6, _run_v6, reads_holdout=True),
}


@dataclass(frozen=True)
class PreRegistration:
    """How the two frozen files compare with the values of the record."""

    status: Literal["matches", "not_recorded", "violated"]
    theta_sha256: str | None  # of the file; None if there is no file
    transform_sha256: str | None
    problems: tuple[str, ...] = ()  # the files that differ from the record

    def describe(self) -> str:
        if self.status == "matches":
            return "match the record"
        if self.status == "not_recorded":
            return "not recorded yet (provisional run)"
        return f"{VIOLATED} ({'; '.join(self.problems)})"


def _file_hash(path: Path) -> str | None:
    """SHA-256 of the file with CRLF as LF, so that a Windows checkout gives the same value."""
    if not path.is_file():
        return None
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _recorded_hash(text: str, name: str, record: Path) -> str | None:
    """The SHA-256 of the file in the record; its format is described in validate.yaml."""
    found = {
        value.lower() for line in text.splitlines() if name in line for value in _HASH.findall(line)
    }
    if len(found) > 1:
        raise UsageError(f"{record.name} states two different SHA-256 values for {name}")
    return found.pop() if found else None


def check_pre_registration(spec: ValidationSpec) -> PreRegistration:
    """Compare the hashes of the frozen files with the record of Task 22.

    A recorded value that differs is a violation, also if the other one is missing.
    """
    paths = spec.pre_registration
    text = paths.record.read_text(encoding="utf-8") if paths.record.is_file() else ""
    hashes: list[str | None] = []
    problems: list[str] = []
    missing = False
    for name, path in (
        ("theta_frozen.json", paths.theta_frozen),
        ("ag_transform.json", paths.ag_transform),
    ):
        actual = _file_hash(path)
        recorded = _recorded_hash(text, name, paths.record)
        hashes.append(actual)
        if recorded is None:
            missing = True
        elif actual != recorded:
            problems.append(
                f"{name} is not there" if actual is None else f"{name} differs from the record"
            )
    status = "violated" if problems else "not_recorded" if missing else "matches"
    return PreRegistration(status, hashes[0], hashes[1], tuple(problems))


@dataclass(frozen=True)
class ValidationOutcome:
    report: Path
    violated: bool


def load_spec(path: Path) -> ValidationSpec:
    try:
        return ValidationSpec.from_file(path)
    except (OSError, ValueError, yaml.YAMLError) as error:
        raise UsageError(f"spec file {path}: {error}") from None


def _items(which: str) -> list[str]:
    names = list(dict.fromkeys(name.strip() for name in which.split(",") if name.strip()))
    if not names:
        raise UsageError("--which names no item")
    unknown = [name for name in names if name not in KNOWN_ITEMS]
    if unknown:
        known = ", ".join(KNOWN_ITEMS)
        raise UsageError(f"unknown item {', '.join(unknown)}; the items are {known}")
    later = [name for name in names if name not in ITEMS]
    if later:
        raise UsageError(f"{', '.join(later)}: not available in this version")
    return names


def _git_commit() -> str:
    """The commit of the repository of the current directory, and whether a tracked file has changes."""

    def git(*arguments: str) -> str:
        done = subprocess.run(["git", *arguments], capture_output=True, check=True)
        return done.stdout.decode("utf-8", "replace").strip()

    try:
        commit = git("rev-parse", "HEAD")
        dirty = git("status", "--porcelain", "--untracked-files=no")
    except (OSError, subprocess.CalledProcessError):
        return "not available"
    return f"{commit} (uncommitted changes)" if dirty else commit


def _theta(path: Path) -> Theta:
    """The frozen weights, or the pre-specified ones while there is no such file."""
    if not path.is_file():
        return prespecified_theta()
    try:
        return load_theta_frozen(path)
    except (OSError, ValueError, KeyError) as error:
        raise UsageError(f"{path.name}: {type(error).__name__}: {error}") from None


def run_validation(
    which: str,
    spec_path: Path,
    out_dir: Path,
    holdout: bool = False,
    reason: str | None = None,
) -> ValidationOutcome:
    """Run the items and write the report. ``UsageError`` is a wrong call (exit code 2).

    Everything that can be wrong with the call is looked at before a use of the hold-out is
    recorded, and the use is recorded before the first input is read.
    """
    names = _items(which)
    if reason is not None and not holdout:
        raise UsageError("--reason needs --holdout")
    if holdout and not any(ITEMS[name].reads_holdout for name in names):
        readers = ", ".join(name for name, item in ITEMS.items() if item.reads_holdout)
        raise UsageError(
            f"--holdout is refused: {', '.join(names)} would read nothing of the hold-out, "
            f"and a use of it would be recorded; the items that read it are {readers}"
        )
    try:
        importlib.import_module("sklearn.metrics")
    except ImportError as error:
        raise UsageError(
            f"validate needs the dev extra (install epispectra[dev]): {error}"
        ) from None
    spec = load_spec(spec_path)
    for name in names:
        ITEMS[name].check(spec, holdout)
    if out_dir.exists() and not out_dir.is_dir():
        raise UsageError(f"--out {out_dir} is not a directory")
    registered = check_pre_registration(spec)
    if holdout and registered.status == "not_recorded":
        raise UsageError(
            "--holdout is refused: the pre-registered values are not recorded yet "
            f"in {spec.pre_registration.record}"
        )
    theta = _theta(spec.pre_registration.theta_frozen)
    loader = InputLoader()
    commit = _git_commit()  # before the hold-out log is written, which changes the tree
    used = "not read (chr8 and chr22 are dropped from every input)"
    # With a violation nothing of the hold-out is read or recorded: only the header is written.
    refused = holdout and registered.status == "violated"
    if refused:
        used = "not read: the run stops at the violated pre-registration"
    elif holdout:
        if not HOLDOUT_LOG.parent.is_dir():
            raise UsageError(
                f"--holdout writes {HOLDOUT_LOG.as_posix()}: run it from the repository root"
            )
        assert registered.theta_sha256 is not None  # the status is "matches"
        try:
            number = loader.open_holdout(
                HOLDOUT_LOG, ",".join(names), registered.theta_sha256, reason
            )
        except ValueError as error:
            raise UsageError(str(error)) from None
        used = f"chr8 and chr22 were read; use number {number}"
        used += f"; reason: {' '.join(reason.split())}" if reason else ""

    header = {
        "git commit": commit,
        "hash rule": "SHA-256 of the file with line endings normalised to LF",
        "theta_frozen.json SHA-256": registered.theta_sha256 or "file not found",
        "ag_transform.json SHA-256": registered.transform_sha256 or "file not found",
        "pre-registered values": registered.describe(),
        "items": ", ".join(names),
        "hold-out": used,
    }
    sections = {HEADER_SECTION: pl.DataFrame({"key": list(header), "value": list(header.values())})}
    acceptance: dict[str, dict[str, object]] = {}
    ag_output = False
    for name in [] if refused else names:
        result = ITEMS[name].run(spec, loader, theta)
        sections |= result.sections
        acceptance |= result.acceptance
        ag_output |= result.ag_output
    report = write_validation_report(out_dir, sections, acceptance, ag_output=ag_output)
    return ValidationOutcome(report, registered.status == "violated")
