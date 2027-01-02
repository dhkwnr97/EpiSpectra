"""Write the measurement report of a run directory: times, memory, counts and A2, A3, A10.

    uv run python scripts/v2/reference_run_report.py RUN_DIR --out FILE

Everything is read from the run directory. A quantity that the run did not record reads
"not recorded", and a criterion that needs it is "not evaluable": nothing passes by default.
The run stores no ledger residual, so it is computed here from ``m5_posterior.parquet``, if
that file is still the one of the stage record. No run records whether a GPU was used;
``--gpu`` states what the person who ran it observed.
"""

import argparse
import json
import re
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import polars as pl

from epispectra.config import config_hash, load_config
from epispectra.core.theta import ANNOTATIONS
from epispectra.pipeline import STAGES
from epispectra.provenance import sha256_file

NOT_RECORDED = "not recorded"
MAX_RESIDUAL = 1e-9  # A2
MAX_SECONDS = 24 * 3600  # A3
MAX_RSS_MB = 24 * 1024  # A10; the records count a MB as 1024 * 1024 bytes
_POSTERIOR = "m5_posterior.parquet"


def _get(data: object, *keys: str) -> Any:
    """``data[key][key]...``, or None if a level lacks the key."""
    for key in keys:
        if not isinstance(data, Mapping):
            return None
        data = data.get(key)
    return data


def _shown(value: object) -> str:
    return NOT_RECORDED if value is None else str(value)


class Starts(NamedTuple):
    """What ``logs/run.log`` says of the starts of the stages."""

    resumed: bool
    repeated: list[str]  # the stages that were started more than once
    unlogged: list[str]  # those with a record but without a start in the log


def _starts(run_dir: Path, stages: Mapping[str, Any]) -> Starts | None:
    """The starts of the stages; None without the log, which is the only record of them."""
    try:
        log = (run_dir / "logs" / "run.log").read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        return None
    started = re.findall(rf"INFO ({'|'.join(STAGES)}): started$", log, re.M)
    resumed = re.search(r"INFO run \S+ resumed$", log, re.M) is not None
    return Starts(
        resumed,
        [name for name in STAGES if started.count(name) > 1],
        [name for name in STAGES if name in stages and name not in started],
    )


def _residual(run_dir: Path, stages: Mapping[str, Any]) -> float | None:
    """The largest ledger residual over all candidates; None if it cannot be told.

    For a run with one signal per locus the error of the sum of alpha of a locus counts too,
    as in the check of M5.
    """
    recorded = _get(stages, "m5", "outputs", _POSTERIOR)
    path = run_dir / _POSTERIOR
    if _get(stages, "m5", "status") != "ok" or recorded is None or not path.is_file():
        return None
    if sha256_file(path) != recorded:
        return None
    table = pl.read_parquet(path, glob=False)
    if table.is_empty():
        return None
    contrib = sum(table[f"contrib_{name}"].to_numpy() for name in ANNOTATIONS)
    error = np.abs(
        table["log_bf"].to_numpy()
        + contrib
        - table["log_z_locus"].to_numpy()
        - table["log_alpha"].to_numpy()
    )
    largest = float(np.max(error))  # np.max keeps a NaN, which then fails
    if "effect" not in table.columns:  # the alphas of several effects do not add up to 1
        sums = table.group_by("locus_id").agg(pl.col("alpha").sum())["alpha"].to_numpy()
        largest = float(np.maximum(largest, np.max(np.abs(sums - 1.0))))
    return largest


def report(run_dir: Path, gpu: str | None = None) -> str:
    """The Markdown report of the run in ``run_dir``, which has a ``manifest.json``."""
    manifest: dict[str, Any] = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    stages: dict[str, Any] = manifest.get("stages") or {}
    unfinished = [name for name in STAGES if _get(stages, name, "status") != "ok"]
    finished = not unfinished

    seconds = {name: _get(stages, name, "seconds") for name in STAGES if name in stages}
    timed = [value for value in seconds.values() if value is not None]
    total = sum(timed) if timed else None
    peaks = [_get(stages, name, "max_rss_mb") for name in stages]
    # 0.0 is what a platform without the measurement writes.
    measured = [value for value in peaks if value]
    complete_peaks = bool(peaks) and len(measured) == len(peaks)
    peak = max(measured) if measured else None

    try:
        cfg_hash = config_hash(load_config(run_dir / "config.resolved.yaml"))
    except (OSError, ValueError):
        cfg_hash = None
    residual = _residual(run_dir, stages)
    cache_hits = _get(manifest, "backend", "cache_hits")
    lookups = _get(manifest, "backend", "lookups")
    starts = _starts(run_dir, stages)

    lines = [
        "# Reference workload run",
        "",
        "Written by `scripts/v2/reference_run_report.py` from the run directory "
        f"`{run_dir.resolve().name}`.",
        "",
    ]
    if not finished:
        lines += [
            "**The run did not finish.** Stages without a successful record: "
            f"{', '.join(unfinished)}. The numbers below cover only what was recorded.",
            "",
        ]
    if starts is None:
        lines += ["The run has no log, so whether it was resumed is not recorded.", ""]
    elif starts.resumed:
        lines += [
            "The run was resumed. The total time is the sum of the recorded stage times; each "
            "stage has the time of its last execution.",
            "",
        ]
        if starts.repeated:
            lines += [
                f"Started more than once: {', '.join(starts.repeated)}. The time of the earlier "
                "attempts is in no record, so the total is short of the time that was spent.",
                "",
            ]
    else:
        lines += ["The total time is the sum of the recorded stage times.", ""]
    if starts is not None and starts.unlogged:
        lines += [
            f"Without a start in the log: {', '.join(starts.unlogged)}. The log is incomplete, so "
            "whether a stage was started more than once is not known.",
            "",
        ]

    lines += [
        "## Stages",
        "",
        "| Stage | Status | Seconds | Peak memory so far (MB) |",
        "| --- | --- | --- | --- |",
    ]
    for name in STAGES:
        status, spent, rss = (
            _get(stages, name, key) for key in ("status", "seconds", "max_rss_mb")
        )
        lines.append(
            f"| {name} | {_shown(status)} | {NOT_RECORDED if spent is None else f'{spent:.1f}'} "
            f"| {f'{rss:.0f}' if rss else NOT_RECORDED} |"
        )

    values: list[tuple[str, str]] = [
        (
            "Total time",
            NOT_RECORDED if total is None else f"{total:.1f} s ({total / 3600:.2f} h)",
        ),
        ("Peak memory", f"{peak:.0f} MB" if peak is not None and complete_peaks else NOT_RECORDED),
        ("Loci", _shown(manifest.get("n_loci"))),
        ("Candidates", _shown(_get(stages, "m5", "rows", _POSTERIOR))),
        ("Lookups", _shown(lookups)),
        ("Cache hits", _shown(cache_hits)),
        ("Failed lookups", _shown(_get(manifest, "backend", "failures"))),
        ("Cards", _shown(_get(stages, "m6", "counts", "cards"))),
        ("Largest ledger residual", NOT_RECORDED if residual is None else f"{residual:.3e}"),
        ("Tool version", _shown(manifest.get("epispectra_version"))),
        ("Config hash", _shown(cfg_hash)),
        ("Bundle version", _shown(manifest.get("bundle_version"))),
        ("Backend", _shown(_get(manifest, "backend", "name"))),
    ]
    lines += ["", "## Totals", "", "| Quantity | Value |", "| --- | --- |"]
    lines += [f"| {name} | {value} |" for name, value in values]

    lines += ["", "## Verdicts", ""]
    lines += [
        f"- A2: {_a2(residual, finished)} (largest ledger residual at most {MAX_RESIDUAL:g}; "
        f"computed by this script from `{_POSTERIOR}`)",
        f"- A3: {_a3(total, finished, len(timed) == len(STAGES), starts, cache_hits)} "
        "(total time at most 24 h)"
        + _cache_note(cache_hits, lookups)
        + _lower_bound_note(total, cache_hits, starts),
        f"- A10: {_a10(peak, finished and complete_peaks, starts, gpu)} "
        f"(peak memory at most 24 GB = {MAX_RSS_MB} MB and no GPU; {_gpu_note(gpu)})"
        + _attempts_note(starts),
    ]
    return "\n".join(lines) + "\n"


def _a2(residual: float | None, finished: bool) -> str:
    if residual is None:
        return "not evaluable"
    if not residual <= MAX_RESIDUAL:
        return "fail"
    return "pass" if finished else "not evaluable"


def _started_once(starts: Starts | None) -> bool:
    """Whether the log shows one start, and no second one, of every recorded stage."""
    return starts is not None and not starts.repeated and not starts.unlogged


def _a3(
    total: float | None,
    finished: bool,
    all_timed: bool,
    starts: Starts | None,
    cache_hits: int | None,
) -> str:
    if total is not None and total > MAX_SECONDS:
        return "fail"  # a cold run, or one with every attempt recorded, takes no less
    if cache_hits != 0:  # A3 measures a run with an empty cache
        return "not evaluable"
    complete = finished and all_timed and _started_once(starts)
    return "pass" if total is not None and complete else "not evaluable"


def _lower_bound_note(total: float | None, cache_hits: int | None, starts: Starts | None) -> str:
    """Why a total above the limit fails although it is not that of a cold, single run."""
    if total is None or total <= MAX_SECONDS:
        return ""
    reasons = []
    if cache_hits:
        reasons.append("results from the cache saved time")
    if starts is not None and starts.repeated:
        reasons.append("the time of the earlier attempts of stages started more than once is lost")
    if not reasons:
        return ""
    return (
        ". The recorded total is a lower bound of the time of a cold, uninterrupted run: "
        f"{' and '.join(reasons)}"
    )


def _a10(peak: float | None, complete: bool, starts: Starts | None, gpu: str | None) -> str:
    if gpu == "used" or (peak is not None and peak > MAX_RSS_MB):
        return "fail"
    complete = complete and _started_once(starts)
    return "pass" if peak is not None and complete and gpu == "none" else "not evaluable"


def _attempts_note(starts: Starts | None) -> str:
    if _started_once(starts):
        return ""
    if starts is None:
        why = "there is no log"
    elif starts.repeated:
        why = "a stage was started more than once"
    else:
        why = "the log lacks the start of a stage"
    return f". The memory of earlier attempts is not recorded ({why})"


def _gpu_note(gpu: str | None) -> str:
    if gpu is None:
        return "GPU use is not recorded by a run; state it with `--gpu none` or `--gpu used`"
    return f"GPU use `{gpu}` as stated by the person who ran this script, not recorded by the run"


def _cache_note(cache_hits: int | None, lookups: int | None) -> str:
    if cache_hits is None:
        return ". The number of cache hits is not recorded"
    if not cache_hits:
        return ""
    return (
        f". {cache_hits} results came from the cache and {_shown(lookups)} were looked up: "
        "the time is not that of a run with an empty cache, which this criterion measures"
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").partition("\n")[0])
    parser.add_argument("run_dir", type=Path, metavar="RUN_DIR", help="directory of a run")
    parser.add_argument("--out", type=Path, required=True, metavar="FILE", help="report to write")
    parser.add_argument(
        "--gpu", choices=("none", "used"), help="what you observed of the GPU during the run"
    )
    args = parser.parse_args(argv)
    if not (args.run_dir / "manifest.json").is_file():
        print(
            f"Error: {args.run_dir} has no manifest.json; is it a run directory? A run that "
            "was killed gets one when it is resumed.",
            file=sys.stderr,
        )
        return 2
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(report(args.run_dir, args.gpu), encoding="utf-8", newline="\n")
    print(args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
