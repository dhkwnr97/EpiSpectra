"""Hashes, run id, stage records, the run manifest and secret redaction.

The manifest, the stage records and the log hold no API key, user name or home path.
"""

import dataclasses
import getpass
import hashlib
import json
import logging
import os
import platform
import re
import subprocess
import sys
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any, Literal, cast

import epispectra
from epispectra.config import Config
from epispectra.schemas import atomic_path

API_KEY_ENV = "ALPHAGENOME_API_KEY"

_REDACTED = "[REDACTED]"
_PACKAGES = (
    "numpy",
    "scipy",
    "polars",
    "pyarrow",
    "pydantic",
    "pyyaml",
    "alphagenome",
    "pyfaidx",
    "pyliftover",
)


def sha256_file(path: Path) -> str:
    """Hex SHA-256 of a file, read in blocks."""
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def make_run_id(started: datetime, cfg_hash: str, input_hash: str) -> str:
    """``YYYYMMDDTHHMMSSZ_<8 hex>``: the start time and a hash of config and input."""
    digest = hashlib.sha256(f"{cfg_hash}:{input_hash}".encode()).hexdigest()
    return f"{started.astimezone(UTC):%Y%m%dT%H%M%SZ}_{digest[:8]}"


def redact(text: str, secrets: Sequence[str]) -> str:
    """Replace every occurrence of each secret with ``[REDACTED]``."""
    for secret in sorted(filter(None, secrets), key=len, reverse=True):
        text = text.replace(secret, _REDACTED)
    return text


def scrub(text: str, secrets: Sequence[str] = ()) -> str:
    """``redact`` plus the API key of the environment, the home path and the user name."""
    home = Path.home()
    hidden = [*secrets, os.environ.get(API_KEY_ENV, "")]
    if len(home.parts) > 1:  # a home of "/" would match every path
        hidden += [str(home), home.as_posix()]
    text = redact(text, hidden)
    try:
        user = getpass.getuser()
    # No user entry, as in some containers; on Windows without USERNAME, no module pwd.
    except (OSError, KeyError, ImportError):
        user = ""
    # Names are matched as whole words, so that a short one does not cut other words.
    for name in filter(None, {user, home.name}):
        pattern = rf"(?<![A-Za-z0-9]){re.escape(name)}(?![A-Za-z0-9])"
        text = re.sub(pattern, _REDACTED, text)
    return text


def _clean(value: object) -> Any:
    """``scrub`` every string inside nested dicts and lists."""
    if isinstance(value, str):
        return scrub(value)
    if isinstance(value, Mapping):
        return {key: _clean(item) for key, item in cast(Mapping[str, object], value).items()}
    if isinstance(value, list | tuple):
        return [_clean(item) for item in cast(Sequence[object], value)]
    return value


class RedactingFormatter(logging.Formatter):
    """Log formatter that removes secrets, the home path and the user name."""

    def __init__(self, fmt: str | None = None, secrets: Sequence[str] = ()) -> None:
        super().__init__(fmt)
        self._secrets = tuple(secrets)

    def format(self, record: logging.LogRecord) -> str:
        # The whole output is cleaned, so that tracebacks are covered too.
        return scrub(super().format(record), self._secrets)


@dataclasses.dataclass(frozen=True)
class StageRecord:
    """What one stage read, wrote and took. ``outputs`` and ``rows`` are keyed by file name."""

    stage: str
    status: Literal["ok", "failed"]
    input_hashes: dict[str, str]
    config_hash: str
    outputs: dict[str, str]
    rows: dict[str, int]
    started: str
    finished: str
    seconds: float
    max_rss_mb: float
    warnings: list[str]
    counts: dict[str, int] = dataclasses.field(default_factory=dict[str, int])


def _record_path(run_dir: Path, stage: str) -> Path:
    return run_dir / "stages" / f"{stage}.json"


def write_stage_record(run_dir: Path, rec: StageRecord) -> None:
    """Write ``stages/<stage>.json``, replacing an earlier record of the stage."""
    data = dataclasses.asdict(rec)
    data["warnings"] = _clean(rec.warnings)
    with atomic_path(_record_path(run_dir, rec.stage)) as temporary:
        temporary.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8", newline="\n")


def stage_is_fresh(
    run_dir: Path, stage: str, input_hashes: Mapping[str, str], config_hash: str
) -> bool:
    """Whether the stage succeeded with these inputs and config and its outputs still exist."""
    try:
        data = json.loads(_record_path(run_dir, stage).read_text(encoding="utf-8"))
        return (
            data["status"] == "ok"
            and data["input_hashes"] == dict(input_hashes)
            and data["config_hash"] == config_hash
            and all((run_dir / name).is_file() for name in data["outputs"])
        )
    except (OSError, ValueError, KeyError):
        return False


def _relative(path: Path, base: Path) -> str:
    """``path`` as a POSIX path relative to ``base``."""
    try:
        return Path(os.path.relpath(path.resolve(), base.resolve())).as_posix()
    except ValueError:  # another Windows drive: no relative path exists
        return path.name


def shown_path(path: Path, base: Path) -> str:
    """``path`` as a log or a report may show it: relative to ``base``, and scrubbed."""
    return scrub(_relative(path, base))


def _config_for_manifest(cfg: Config) -> dict[str, Any]:
    """The resolved config with every path written relative to ``out_dir``."""
    data = cfg.model_dump(mode="json")
    for section in type(cfg).model_fields:
        model = getattr(cfg, section)
        for field in type(model).model_fields:
            value = getattr(model, field)
            if isinstance(value, Path):
                data[section][field] = _relative(value, cfg.runtime.out_dir)
    return data


def _git_commit() -> str | None:
    """Commit of a source checkout; None for an installed package or without git."""
    root = Path(__file__).resolve().parents[2]
    # Without this check git would report the repository around an installed package.
    if not (root / ".git").exists():
        return None
    try:
        result = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip()


def _package_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for name in _PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def build_manifest(run_dir: Path, cfg: Config, extra: Mapping[str, object]) -> dict[str, Any]:
    """The content of ``manifest.json``.

    ``extra`` adds to or overrides the top-level entries; a dict given for a dict
    entry (``backend``) is merged into it. Paths are relative to ``out_dir``.
    """
    sumstats = cfg.input.sumstats
    found = sumstats.is_file()
    stages = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted((run_dir / "stages").glob("*.json"))
    ]
    manifest: dict[str, Any] = {
        "run_dir": _relative(run_dir, cfg.runtime.out_dir),
        "input": {
            "path": _relative(sumstats, cfg.runtime.out_dir),
            "sha256": sha256_file(sumstats) if found else None,
            "bytes": sumstats.stat().st_size if found else None,
        },
        "config": _config_for_manifest(cfg),
        "epispectra_version": epispectra.__version__,
        "git_commit": _git_commit(),
        "python_version": platform.python_version(),
        "packages": _package_versions(),
        "os": f"{platform.system()} {platform.release()} {platform.machine()}",
        "seed": cfg.runtime.seed,
        "bundle_version": None,
        "bundle_doi": None,
        "theta_frozen_version": None,
        "backend": {
            "name": cfg.sequence.backend,
            "model_version": None,
            "scorer_hash": None,
            "lookups": 0,
            "cache_hits": 0,
            "failures": 0,
        },
        "stages": {record["stage"]: record for record in stages},
    }
    for key, value in extra.items():
        current = manifest.get(key)
        if isinstance(current, dict) and isinstance(value, Mapping):
            merged = cast(dict[str, Any], current) | dict(cast(Mapping[str, Any], value))
            manifest[key] = merged
        else:
            manifest[key] = value
    return cast(dict[str, Any], _clean(manifest))


def peak_rss_mb() -> float:
    """Peak resident memory of this process in MB; 0.0 where it cannot be read."""
    try:
        if sys.platform == "win32":
            import ctypes
            from ctypes import wintypes

            class Counters(ctypes.Structure):  # PROCESS_MEMORY_COUNTERS
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            kernel32 = ctypes.WinDLL("kernel32")
            kernel32.GetCurrentProcess.restype = wintypes.HANDLE
            psapi = ctypes.WinDLL("psapi")
            psapi.GetProcessMemoryInfo.argtypes = [
                wintypes.HANDLE,
                ctypes.POINTER(Counters),
                wintypes.DWORD,
            ]
            psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
            counters = Counters(cb=ctypes.sizeof(Counters))
            process = kernel32.GetCurrentProcess()
            if not psapi.GetProcessMemoryInfo(process, ctypes.byref(counters), counters.cb):
                return 0.0
            return int(counters.PeakWorkingSetSize) / 1024**2
        else:
            import resource

            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            # Bytes on macOS, kilobytes elsewhere.
            return peak / (1024**2 if sys.platform == "darwin" else 1024)
    except Exception:  # a missing measurement must not fail a stage
        return 0.0


def make_stage_record(
    stage: str,
    run_dir: Path,
    *,
    input_hashes: Mapping[str, str],
    config_hash: str,
    outputs: Sequence[str],
    rows: Mapping[str, int],
    warnings: Sequence[str],
    started: datetime,
    counts: Mapping[str, int] | None = None,
) -> StageRecord:
    """The record of a stage that succeeded; hashes the ``outputs`` files in ``run_dir``."""
    finished = datetime.now(UTC)
    return StageRecord(
        stage=stage,
        status="ok",
        input_hashes=dict(input_hashes),
        config_hash=config_hash,
        outputs={name: sha256_file(run_dir / name) for name in outputs},
        rows=dict(rows),
        started=started.astimezone(UTC).isoformat(),
        finished=finished.isoformat(),
        seconds=max(0.0, (finished - started).total_seconds()),
        max_rss_mb=peak_rss_mb(),
        warnings=list(warnings),
        counts=dict(counts or {}),
    )
