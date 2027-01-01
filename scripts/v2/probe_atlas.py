"""Measure the AlphaGenome Atlas lookup service and write a summary report.

Run on the owner's machine with ``ALPHAGENOME_API_KEY`` set::

    uv run python scripts/v2/probe_atlas.py --out design/v2/measurements/atlas_probe.json

The report holds scorer descriptions, timings and error messages. Of the scores
themselves it keeps only the minimum and maximum per scorer. A step that fails is
recorded as ``error_type`` / ``error_message`` and the probe goes on. One line per
step goes to stderr.

The client cannot receive a message over 4 MB, and all scorers together are about
0.68 MB per variant. So intervals (32 bp, 96 variants per request) ask for one small
scorer only (with up to two fallbacks), and every scorer is asked about with ``query_variants``, which sends
one request per variant.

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
from collections import Counter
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

MESSAGE_LIMIT_BYTES = 4 * 1024 * 1024  # gRPC default receive limit of the client
FALLBACK_LIGHT_SCORER = "AVI_SCORE"  # used only if the scorer metadata cannot be read
# If the light scorer's intervals give no variants, up to two more scorers are tried.
# Their size is estimated from the first real run (65 MB for 96 variants x 9440 tracks).
MAX_LIGHT_ATTEMPTS = 3
ESTIMATED_BYTES_PER_TRACK = 72
SIZE_SAFETY_FACTOR = 2
N_SCORER_SAMPLE = 3
PROFILE_VARIANTS = 20
PROFILE_WORKERS = 10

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


def _progress(step: str) -> None:
    """Say which step starts; ``step`` holds names of steps and counts only."""
    print(f"probe: {step}", file=sys.stderr, flush=True)


def _why_no_variants(intervals: list[dict[str, Any]]) -> str:
    """Say whether the interval queries failed or came back empty."""
    failed = sum("error_type" in entry for entry in intervals)
    if failed == len(intervals):
        return "every interval query failed"
    if failed == 0:
        return "the interval queries returned no variants"
    return f"{failed} interval queries failed and the rest returned no variants"


def _probe_lookups(
    client: Any,
    genome: Any,
    ref_bases: dict[int, str],
    scorers: list[str],
    intervals: list[dict[str, Any]],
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
        _progress("failing lookup: " + ("wrong REF" if build is mismatch else "1 bp deletion"))
        try:
            if not ref_bases:
                raise RuntimeError(f"no reference bases: {_why_no_variants(intervals)}")
            result = client.query_variants([build()], requested_scorers=scorers, progress_bar=False)
            rows = sum(data.n_obs for data in result.values())
        except Exception as error:  # the exception type is the measurement
            results[field] = dict(_error(error))
        else:
            message = f"no exception; {rows} score rows returned"
            results[field] = {"error_type": None, "error_message": message}
    return results


def _query_intervals(
    client: Any, genome: Any, count: int, scorer: str
) -> tuple[list[dict[str, Any]], list[Any]]:
    """Query ``count`` adjacent intervals for one small scorer.

    Returns one timing (or error) entry per interval and the distinct variants in
    genome order.
    """
    entries: list[dict[str, Any]] = []
    found: dict[str, Any] = {}
    for index in range(count):
        _progress(f"interval query {index + 1}/{count}")
        start = PROBE_START + index * PROBE_WIDTH
        try:
            interval = genome.Interval(PROBE_CHROMOSOME, start, start + PROBE_WIDTH)
            started = time.perf_counter()
            scores = client.query_interval(interval, requested_scorers=[scorer], progress_bar=False)
            seconds = time.perf_counter() - started
            # Gene-level scorers repeat a variant once per gene, and may have no rows.
            variants = {
                str(v): v for data in scores.values() if data.n_obs for v in data.obs["variant"]
            }
        except Exception as error:
            entries.append({"scorer": scorer, "n_variants": 0, "seconds": None, **_error(error)})
            continue
        entries.append({"scorer": scorer, "n_variants": len(variants), "seconds": seconds})
        found.update(variants)
    ordered = sorted(
        found.values(), key=lambda v: (v.position, v.reference_bases, v.alternate_bases)
    )
    return entries, ordered


def _light_candidates(metadata: Any, names: list[str], first: str) -> list[str]:
    """``first``, then the smallest other scorers whose 32 bp chunk surely fits."""

    def fits(name: str) -> bool:
        size = len(metadata[name].track_metadata) * SNVS_PER_INTERVAL * ESTIMATED_BYTES_PER_TRACK
        return 0 < size * SIZE_SAFETY_FACTOR <= MESSAGE_LIMIT_BYTES

    others = sorted(
        (name for name in names if name != first and fits(name)),
        key=lambda name: len(metadata[name].track_metadata),
    )
    return [first, *others][:MAX_LIGHT_ATTEMPTS]


def _find_light_scorer(
    client: Any, genome: Any, count: int, candidates: list[str]
) -> tuple[str, list[dict[str, Any]], list[Any], list[dict[str, Any]]]:
    """Try each candidate until its intervals return variants.

    Returns the scorer to use (the first candidate if none worked), the interval
    entries and variants of the attempt used (else the last), and every attempt.
    """
    attempts: list[dict[str, Any]] = []
    intervals: list[dict[str, Any]] = []
    for index, scorer in enumerate(candidates):
        _progress(f"light scorer attempt {index + 1}/{len(candidates)}")
        intervals, variants = _query_intervals(client, genome, count, scorer)
        attempt = {"scorer": scorer, "intervals_tried": len(intervals), "n_variants": len(variants)}
        failed = next((entry for entry in intervals if "error_type" in entry), None)
        if failed:
            attempt.update({key: failed[key] for key in ("error_type", "error_message")})
        attempts.append(attempt)
        if variants:
            return scorer, intervals, variants, attempts
    return candidates[0], intervals, [], attempts


def _time_metadata(client: Any) -> tuple[float | None, dict[str, str] | None]:
    """Time one metadata request; every ``query_variants`` call makes one too."""
    _progress("timing one metadata request")
    try:
        started = time.perf_counter()
        client.scorer_metadata()
        return time.perf_counter() - started, None
    except Exception as error:
        return None, _error(error)


def _timed_lookup(
    client: Any,
    variants: list[Any],
    scorers: list[str],
    max_workers: int,
    ontology_terms: list[str] | None = None,
) -> tuple[float | None, dict[str, str], Any]:
    """Time one ``query_variants`` call.

    Returns the seconds, the error fields and the scores; on failure the seconds
    and scores are None.
    """
    try:
        if not variants:
            raise RuntimeError("no variants to look up")
        started = time.perf_counter()
        result = client.query_variants(
            variants,
            requested_scorers=scorers,
            ontology_terms=ontology_terms,
            progress_bar=False,
            max_workers=max_workers,
        )
        return time.perf_counter() - started, {}, result
    except Exception as error:
        return None, _error(error), None


def _run_entry(
    profile: str,
    scorers: list[str],
    max_workers: int,
    variants: list[Any],
    seconds: float | None,
) -> dict[str, Any]:
    return {
        "profile": profile,
        "scorers": scorers,
        "max_workers": max_workers,
        "variants": len(variants),
        "seconds": seconds,
        "variants_per_s": None if seconds is None else len(variants) / max(seconds, 1e-9),
    }


def _measure_throughput(
    client: Any, slices: list[list[Any]], workers: tuple[int, ...], scorers: list[str]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Time each worker count on its own slice, then repeat the first slice.

    The repeat shows how much a server-side cache speeds up a second lookup.
    """
    runs: list[dict[str, Any]] = []
    for index, (max_workers, variants) in enumerate(zip(workers, slices, strict=True)):
        _progress(
            f"throughput run {index + 1}/{len(workers)}: "
            f"max_workers={max_workers}, {len(variants)} variants"
        )
        seconds, error, _ = _timed_lookup(client, variants, scorers, max_workers)
        runs.append({**_run_entry("avi", scorers, max_workers, variants, seconds), **error})
    _progress(f"cache check: {len(slices[0])} variants again")
    seconds, error, _ = _timed_lookup(client, slices[0], scorers, workers[0])
    cache_check = {
        "profile": "avi",
        "scorers": scorers,
        "max_workers": workers[0],
        "variants": len(slices[0]),
        "seconds_first": runs[0]["seconds"],
        "seconds_repeat": seconds,
        **error,
    }
    return runs, cache_check


def _context_filter(metadata: Any) -> tuple[list[str], str | None]:
    """The scorers with ontology terms and the term found in most of their track tables.

    Ties go to the term with more tracks, then to the first in alphabetical order.
    """
    names: list[str] = []
    tables: Counter[str] = Counter()
    tracks: Counter[str] = Counter()
    for name, scorer in metadata.items():
        if "ontology_curie" not in scorer.track_metadata.columns:
            continue
        names.append(name)
        curies = [str(c) for c in scorer.track_metadata["ontology_curie"].dropna() if str(c)]
        tracks.update(curies)
        tables.update(set(curies))
    if not tables:
        return names, None
    return names, min(tables, key=lambda c: (-tables[c], -tracks[c], c))


def _profile_run(
    client: Any,
    profile: str,
    scorers: list[str],
    variants: list[Any],
    curie: str | None = None,
    unavailable: str | None = None,
) -> dict[str, Any]:
    """Time a track-level lookup and measure what it returns."""
    _progress(f"profile '{profile}': {len(scorers)} scorers, {len(variants)} variants")
    if unavailable is None:
        terms = None if curie is None else [curie]
        seconds, error, result = _timed_lookup(client, variants, scorers, PROFILE_WORKERS, terms)
    else:
        seconds, error, result = None, _error(RuntimeError(unavailable)), None
    entry = _run_entry(profile, scorers, PROFILE_WORKERS, variants, seconds)
    entry.update(ontology_curie=curie, tracks_returned=None, bytes_per_variant=None)
    if result is not None:
        try:
            entry["tracks_returned"] = sum(int(data.n_vars) for data in result.values())
            total = sum(_score_bytes(data) for data in result.values())
            entry["bytes_per_variant"] = total / len(variants)
        except Exception as measure_error:
            error = _error(measure_error)
    return {**entry, **error}


def _min_max(arrays: list[Any]) -> tuple[float | None, float | None]:
    """Smallest and largest finite value over all arrays, or None if there is none."""
    values = np.concatenate([np.ravel(a) for a in arrays]) if arrays else np.empty(0)
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return None, None
    return float(finite.min()), float(finite.max())


def _describe_scorer(client: Any, name: str, metadata: Any, sample: list[Any]) -> dict[str, Any]:
    """Describe one scorer from its metadata and its scores for the sample variants."""
    fields = (
        "is_signed",
        "n_tracks",
        "var_columns",
        "has_quantiles",
        "quantile_min",
        "quantile_max",
        "raw_min",
        "raw_max",
        "obs_per_variant",
        "bytes_per_variant",
    )
    entry: dict[str, Any] = {"name": name, **dict.fromkeys(fields)}
    try:
        tracks = metadata.track_metadata
        entry["is_signed"] = bool(metadata.is_signed)
        entry["n_tracks"] = len(tracks)
        entry["var_columns"] = [str(column) for column in tracks.columns]
        _, error, result = _timed_lookup(client, sample, [name], PROFILE_WORKERS)
        if error:
            return {**entry, **error}
        data = result.get(name)
        if data is None:
            entry.update(obs_per_variant=0.0, bytes_per_variant=0.0)
            return entry
        has_quantiles = "quantiles" in data.layers
        entry["n_tracks"] = int(data.n_vars)
        entry["has_quantiles"] = has_quantiles
        entry["raw_min"], entry["raw_max"] = _min_max([data.X])
        if has_quantiles:
            entry["quantile_min"], entry["quantile_max"] = _min_max([data.layers["quantiles"]])
        entry["obs_per_variant"] = data.n_obs / len(sample)
        entry["bytes_per_variant"] = _score_bytes(data) / len(sample)
    except Exception as error:
        return {**entry, **_error(error)}
    return entry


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

    The scorer sample, each throughput run and each profile run look up their own
    SNVs. If the intervals give too few, the runs get smaller slices
    (``n_variants_per_run``). A failing step is recorded in its place and does not
    stop the probe.
    """
    # Imported here so that loading this module does not import alphagenome.
    from alphagenome.data import genome

    _progress("scorer metadata")
    metadata: Any = {}
    metadata_error: dict[str, str] | None = None
    try:
        metadata = client.scorer_metadata()
        names = list(metadata)
    except Exception as error:
        metadata_error = _error(error)
        names = []
    metadata_seconds, metadata_seconds_error = _time_metadata(client)

    def n_tracks(name: str) -> float:
        return len(metadata[name].track_metadata) or math.inf  # no table: size unknown

    # "AVI_SCORE" itself, not the larger AVI feature scorers.
    avi = min((n for n in names if "avi" in n.lower()), key=n_tracks, default=None)
    light = avi or min(names, key=n_tracks, default=FALLBACK_LIGHT_SCORER)

    extra = min(n_variants, PROFILE_VARIANTS)
    needed = N_SCORER_SAMPLE + len(workers) * n_variants + 2 * extra
    light, intervals, variants, attempts = _find_light_scorer(
        client,
        genome,
        math.ceil(needed / SNVS_PER_INTERVAL),
        _light_candidates(metadata, names, light),
    )
    sample, rest = variants[:N_SCORER_SAMPLE], variants[N_SCORER_SAMPLE:]
    extra = min(extra, len(rest) // (len(workers) + 2))
    per_run = min(n_variants, (len(rest) - 2 * extra) // len(workers))
    slices = [rest[run * per_run : (run + 1) * per_run] for run in range(len(workers))]
    start = len(workers) * per_run
    all_slice, context_slice = rest[start : start + extra], rest[start + extra : start + 2 * extra]

    described: list[dict[str, Any]] = []
    for index, name in enumerate(names):
        _progress(f"describing scorer {index + 1}/{len(names)}")
        described.append(_describe_scorer(client, name, metadata[name], sample))

    throughput, cache_check = _measure_throughput(client, slices, workers, [light])

    context_names: list[str] = []
    curie: str | None = None
    context_problem = "scorer metadata unavailable"
    if not metadata_error:
        try:
            context_names, curie = _context_filter(metadata)
            context_problem = "no scorer has an ontology term"
        except Exception as error:
            context_problem = f"ontology terms unreadable: {type(error).__name__}"
    profile_runs = [
        _profile_run(
            client,
            "all",
            names,
            all_slice,
            unavailable="scorer metadata unavailable" if metadata_error else None,
        ),
        _profile_run(
            client,
            "context",
            context_names,
            context_slice,
            curie=curie,
            unavailable=context_problem if curie is None else None,
        ),
    ]

    ref_bases = {v.position: v.reference_bases for v in variants}
    lookups = _probe_lookups(client, genome, ref_bases, [light], intervals)

    return {
        "package_version": version("alphagenome"),
        "message_limit_bytes": MESSAGE_LIMIT_BYTES,
        "scorers": metadata_error or described,
        "avi_scorer": avi,
        "light_scorer": light,
        "light_scorer_attempts": attempts,
        "metadata_seconds": metadata_seconds,
        "metadata_seconds_error": metadata_seconds_error,
        "n_scorer_sample": len(sample),
        "n_variants_per_run": per_run,
        "throughput": throughput,
        "cache_check": cache_check,
        "profile_runs": profile_runs,
        "interval_query": intervals[0],
        "interval_queries": intervals,
        **lookups,
        "bytes_per_variant": profile_runs[0]["bytes_per_variant"],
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
