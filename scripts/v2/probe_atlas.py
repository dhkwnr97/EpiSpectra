"""Measure the AlphaGenome Atlas lookup service and write a summary report.

Run on the owner's machine with ``ALPHAGENOME_API_KEY`` set::

    uv run python scripts/v2/probe_atlas.py --out design/v2/measurements/atlas_probe.json

The report holds scorer descriptions, timings and error messages. Of the scores
themselves it keeps only the minimum and maximum per scorer. A step that fails is
recorded as ``error_type`` / ``error_message`` and the probe goes on.

Exit status: 0 report written and a throughput run succeeded; 1 no report (no key,
no client, or it cannot be written); 2 usage error, including an ``--out`` that is a
directory; 3 report written but no throughput run succeeded.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
from collections.abc import Sequence
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np

KEY_VARIABLE = "ALPHAGENOME_API_KEY"
DEFAULT_WORKERS = (1, 5, 10, 20)
DEFAULT_N_VARIANTS = 50

# Adjacent 32 bp windows on chr1 from this start (0-based, half-open), 96 possible SNVs each.
PROBE_CHROMOSOME = "chr1"
PROBE_START = 1_000_000
PROBE_WIDTH = 32
SNVS_PER_INTERVAL = PROBE_WIDTH * 3

CHANNEL_TIMEOUT_S = 60.0
MAX_MESSAGE_CHARS = 500

_ASSIGNED_SECRET = re.compile(
    r"(?i)(x-goog-api-key|api[_-]?key|authorization|token|key)([\"']?\s*[:=]\s*[\"']?)[^\s,;)\"']+"
)
_LONG_TOKEN = re.compile(r"[A-Za-z0-9_\-]{24,}")
# Everything from the start of a local path to the end of the line: user names
# and folder names may contain spaces.
_LOCAL_PATH = re.compile(r"((?<![A-Za-z])[A-Za-z]:[\\/]|\\\\|/(home|Users|root)/).*")


def _sanitize(message: str) -> str:
    """Return ``message`` as ASCII with keys and local paths removed."""
    key = os.environ.get(KEY_VARIABLE)
    if key:
        message = message.replace(key, "<redacted>")
    # Paths first: the secret pattern could otherwise eat a drive prefix.
    message = _LOCAL_PATH.sub("<path>", message)
    message = _ASSIGNED_SECRET.sub(r"\1\2<redacted>", message)
    message = _LONG_TOKEN.sub("<redacted>", message)
    return message.encode("ascii", "replace").decode("ascii")[:MAX_MESSAGE_CHARS]


def _error(error: Exception) -> dict[str, str]:
    return {"error_type": type(error).__name__, "error_message": _sanitize(str(error))}


def _probe_lookups(
    client: Any, genome: Any, ref_bases: dict[int, str], scorers: list[str]
) -> dict[str, dict[str, str | None]]:
    """Look up an SNV with a wrong REF and a 1 bp deletion, built from real REF bases."""

    def mismatch() -> Any:
        position = min(ref_bases)
        wrong_ref, alt = [base for base in "ACGT" if base != ref_bases[position]][:2]
        return genome.Variant(PROBE_CHROMOSOME, position, wrong_ref, alt)

    def deletion() -> Any:
        position = min(p for p in ref_bases if p + 1 in ref_bases)
        anchor = ref_bases[position]
        return genome.Variant(PROBE_CHROMOSOME, position, anchor + ref_bases[position + 1], anchor)

    results: dict[str, dict[str, str | None]] = {}
    for field, build in (("missing_variant_error", mismatch), ("indel_error", deletion)):
        try:
            if not ref_bases:
                raise RuntimeError("no reference bases: every interval query failed")
            result = client.query_variants([build()], requested_scorers=scorers, progress_bar=False)
            rows = sum(data.n_obs for data in result.values())
        except Exception as error:  # the exception type is the measurement
            results[field] = dict(_error(error))
        else:
            message = f"no exception; {rows} score rows returned"
            results[field] = {"error_type": None, "error_message": message}
    return results


def _query_intervals(
    client: Any, genome: Any, count: int, scorers: list[str]
) -> tuple[list[dict[str, Any]], list[Any], list[dict[str, Any]]]:
    """Query ``count`` adjacent intervals.

    Returns one timing (or error) entry per interval, the distinct variants in
    genome order, and the score mappings of the intervals that succeeded.
    """
    entries: list[dict[str, Any]] = []
    found: dict[str, Any] = {}
    results: list[dict[str, Any]] = []
    for index in range(count):
        start = PROBE_START + index * PROBE_WIDTH
        try:
            interval = genome.Interval(PROBE_CHROMOSOME, start, start + PROBE_WIDTH)
            started = time.perf_counter()
            scores = client.query_interval(interval, requested_scorers=scorers, progress_bar=False)
            seconds = time.perf_counter() - started
            # Gene-level scorers repeat a variant once per gene, and may have no rows.
            variants = {
                str(v): v for data in scores.values() if data.n_obs for v in data.obs["variant"]
            }
        except Exception as error:
            entries.append({"n_variants": 0, "seconds": None, **_error(error)})
            continue
        entries.append({"n_variants": len(variants), "seconds": seconds})
        found.update(variants)
        results.append(dict(scores))
    ordered = sorted(
        found.values(), key=lambda v: (v.position, v.reference_bases, v.alternate_bases)
    )
    return entries, ordered, results


def _timed_lookup(
    client: Any, variants: list[Any], scorers: list[str], max_workers: int
) -> tuple[float | None, dict[str, str]]:
    """Time one ``query_variants`` call; on failure return no time and the error."""
    try:
        if not variants:
            raise RuntimeError("no variants to look up")
        started = time.perf_counter()
        client.query_variants(
            variants, requested_scorers=scorers, progress_bar=False, max_workers=max_workers
        )
        return time.perf_counter() - started, {}
    except Exception as error:
        return None, _error(error)


def _measure_throughput(
    client: Any, slices: list[list[Any]], workers: tuple[int, ...], scorers: list[str]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Time each worker count on its own slice, then repeat the first slice.

    The repeat shows how much a server-side cache speeds up a second lookup.
    """
    runs: list[dict[str, Any]] = []
    for max_workers, variants in zip(workers, slices, strict=True):
        seconds, error = _timed_lookup(client, variants, scorers, max_workers)
        rate = None if seconds is None else len(variants) / max(seconds, 1e-9)
        runs.append(
            {
                "max_workers": max_workers,
                "variants": len(variants),
                "seconds": seconds,
                "variants_per_s": rate,
                **error,
            }
        )
    seconds, error = _timed_lookup(client, slices[0], scorers, workers[0])
    cache_check = {
        "max_workers": workers[0],
        "variants": len(slices[0]),
        "seconds_first": runs[0]["seconds"],
        "seconds_repeat": seconds,
        **error,
    }
    return runs, cache_check


def _min_max(arrays: list[Any]) -> tuple[float | None, float | None]:
    """Smallest and largest finite value over all arrays, or None if there is none."""
    values = np.concatenate([np.ravel(a) for a in arrays]) if arrays else np.empty(0)
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return None, None
    return float(finite.min()), float(finite.max())


def _describe_scorer(
    name: str, metadata: Any, results: list[Any], n_variants: int
) -> dict[str, Any]:
    """Describe one scorer from the AnnData objects it returned, one per interval."""
    tracks = metadata.track_metadata
    quantiles = [data.layers["quantiles"] for data in results if "quantiles" in data.layers]
    raw_min, raw_max = _min_max([data.X for data in results])
    quantile_min, quantile_max = _min_max(quantiles)
    return {
        "name": name,
        "is_signed": bool(metadata.is_signed),
        "n_tracks": int(results[0].n_vars) if results else len(tracks),
        "var_columns": [str(column) for column in tracks.columns],
        "has_quantiles": bool(quantiles),
        "quantile_min": quantile_min,
        "quantile_max": quantile_max,
        "raw_min": raw_min,
        "raw_max": raw_max,
        "obs_per_variant": sum(data.n_obs for data in results) / n_variants if results else 0.0,
    }


def _score_bytes(data: Any) -> int:
    """Bytes of the raw and quantile scores as uncompressed float32."""
    arrays = [data.X]
    if "quantiles" in data.layers:
        arrays.append(data.layers["quantiles"])
    return sum(np.asarray(array).size for array in arrays) * np.dtype(np.float32).itemsize


def build_report(
    client: Any, *, workers: tuple[int, ...] = DEFAULT_WORKERS, n_variants: int = DEFAULT_N_VARIANTS
) -> dict[str, Any]:
    """Probe an ``AtlasClient`` and return a JSON-serialisable report.

    Each throughput run looks up its own ``n_variants`` SNVs. If the intervals give
    too few, every run gets an equally smaller slice (``n_variants_per_run``). A
    failing step is recorded in its place and does not stop the probe.
    """
    # Imported here so that loading this module does not import alphagenome.
    from alphagenome.data import genome

    metadata: Any = {}
    metadata_error: dict[str, str] | None = None
    try:
        metadata = client.scorer_metadata()
        scorers = list(metadata)
    except Exception as error:
        metadata_error = _error(error)
        scorers = []  # no scorer filter: the service returns every scorer

    n_intervals = math.ceil(len(workers) * n_variants / SNVS_PER_INTERVAL)
    intervals, variants, results = _query_intervals(client, genome, n_intervals, scorers)

    per_run = min(n_variants, len(variants) // len(workers))
    slices = [variants[run * per_run : (run + 1) * per_run] for run in range(len(workers))]
    throughput, cache_check = _measure_throughput(client, slices, workers, scorers)

    ref_bases = {v.position: v.reference_bases for v in variants}
    lookups = _probe_lookups(client, genome, ref_bases, scorers)

    described: list[dict[str, Any]] = []
    for name in scorers:
        try:
            returned = [scores[name] for scores in results if name in scores]
            described.append(_describe_scorer(name, metadata[name], returned, len(variants) or 1))
        except Exception as error:
            described.append({"name": name, **_error(error)})

    total_bytes = sum(_score_bytes(data) for scores in results for data in scores.values())
    return {
        "package_version": version("alphagenome"),
        "scorers": metadata_error or described,
        "avi_scorer": next((name for name in scorers if "avi" in name.lower()), None),
        "n_variants_per_run": per_run,
        "throughput": throughput,
        "cache_check": cache_check,
        "interval_query": intervals[0],
        "interval_queries": intervals,
        **lookups,
        "bytes_per_variant": total_bytes / len(variants) if variants else None,
    }


def _positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def _check_writable(out: Path) -> None:
    """Raise OSError if ``out`` cannot be written; leave an existing file untouched."""
    out.parent.mkdir(parents=True, exist_ok=True)
    existed = out.exists()
    with out.open("a", encoding="utf-8"):
        pass
    if not existed:
        out.unlink()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Measure the AlphaGenome Atlas lookup service.")
    parser.add_argument("--out", required=True, help="path of the JSON report")
    parser.add_argument("--workers", type=_positive_int, nargs="+", default=list(DEFAULT_WORKERS))
    parser.add_argument("--n-variants", type=_positive_int, default=DEFAULT_N_VARIANTS)
    args = parser.parse_args(argv)
    out = Path(args.out)
    if out.is_dir():
        parser.error("--out is a directory; give a file path")

    api_key = os.environ.get(KEY_VARIABLE)
    if not api_key:
        print(f"ERROR: set the {KEY_VARIABLE} environment variable.", file=sys.stderr)
        return 1

    try:
        _check_writable(out)  # fail before probing, not after
    except OSError as error:  # the error text names the path, so print only its type
        print(f"ERROR: cannot write the --out file: {type(error).__name__}", file=sys.stderr)
        return 1

    try:
        from alphagenome.atlas import atlas

        client = atlas.create(api_key, timeout=CHANNEL_TIMEOUT_S)
        report = build_report(client, workers=tuple(args.workers), n_variants=args.n_variants)
        out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    except Exception as error:  # no traceback: it could show paths or request metadata
        print(f"ERROR: {type(error).__name__}: {_sanitize(str(error))}", file=sys.stderr)
        return 1
    if all(run["seconds"] is None for run in report["throughput"]):
        print("Report written, but no throughput run succeeded.", file=sys.stderr)
        return 3
    print("Report written.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
