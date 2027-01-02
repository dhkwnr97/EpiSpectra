"""Validation (M7): the spec file, the pre-registration record and the run of the items.

A new item is an entry of ``ITEMS`` with its input section in ``ValidationSpec``. Every
input it reads goes through the ``InputLoader`` that it is given.
"""

import hashlib
import importlib
import re
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import polars as pl
import yaml
from pydantic import BaseModel, ConfigDict

from epispectra.core.theta import Theta, load_theta_frozen, prespecified_theta
from epispectra.pipeline import UsageError
from epispectra.validate.report import (
    HEADER_SECTION,
    HOLDOUT_LOG,
    InputLoader,
    ItemResult,
    write_validation_report,
)
from epispectra.validate.sim import run_v2

KNOWN_ITEMS = ("v1", "v2", "v3", "v4", "v5", "v6")
VIOLATED = "pre-registration violated"
_HASH = re.compile(r"(?<![0-9a-fA-F])[0-9a-fA-F]{64}(?![0-9a-fA-F])")


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class PreRegistrationSpec(_Section):
    record: Path  # its format is described in design/v2/validation/validate.yaml
    theta_frozen: Path
    ag_transform: Path


class V2Spec(_Section):
    windows: Path  # directory of the window .npz files


class ValidationSpec(_Section):
    """The YAML file of ``--spec``. Relative paths are read from the current directory."""

    pre_registration: PreRegistrationSpec
    v2: V2Spec | None = None


@dataclass(frozen=True)
class Item:
    check: Callable[[ValidationSpec], None]  # raises UsageError; reads no input
    run: Callable[[ValidationSpec, InputLoader, Theta], ItemResult]


def _check_v2(spec: ValidationSpec) -> None:
    if spec.v2 is None:
        raise UsageError("v2: the spec file has no section v2")
    if not any(spec.v2.windows.glob("*.npz")):
        raise UsageError(f"v2: no .npz file in the windows directory {spec.v2.windows}")


def _run_v2(spec: ValidationSpec, loader: InputLoader, theta: Theta) -> ItemResult:
    assert spec.v2 is not None  # _check_v2
    return run_v2(spec.v2.windows, loader, theta)


ITEMS: dict[str, Item] = {"v2": Item(_check_v2, _run_v2)}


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
        return ValidationSpec.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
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
    """The commit of the repository of the current directory, and whether it has changes."""

    def git(*arguments: str) -> str:
        done = subprocess.run(["git", *arguments], capture_output=True, check=True)
        return done.stdout.decode("utf-8", "replace").strip()

    try:
        commit = git("rev-parse", "HEAD")
        dirty = git("status", "--porcelain")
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
    try:
        importlib.import_module("sklearn.metrics")
    except ImportError as error:
        raise UsageError(
            f"validate needs the dev extra (install epispectra[dev]): {error}"
        ) from None
    spec = load_spec(spec_path)
    for name in names:
        ITEMS[name].check(spec)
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
    for name in [] if refused else names:
        result = ITEMS[name].run(spec, loader, theta)
        sections |= result.sections
        acceptance |= result.acceptance
    report = write_validation_report(out_dir, sections, acceptance)
    return ValidationOutcome(report, registered.status == "violated")
