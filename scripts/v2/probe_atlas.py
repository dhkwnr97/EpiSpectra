"""Measure the AlphaGenome Atlas lookup service and write a summary report.

Run on the owner's machine with ``ALPHAGENOME_API_KEY`` set::

    uv run python scripts/v2/probe_atlas.py --out design/v2/measurements/atlas_probe.json

The report holds scorer descriptions, timings and error messages. Of the scores
themselves it keeps only the minimum and maximum per scorer.
"""

from __future__ import annotations

import argparse
import json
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

# One 32 bp window on chr1, 0-based half-open: 96 possible SNVs.
PROBE_CHROMOSOME = "chr1"
PROBE_START = 1_000_000
PROBE_WIDTH = 32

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
    message = _ASSIGNED_SECRET.sub(r"\1\2<redacted>", message)
    message = _LOCAL_PATH.sub("<path>", message)
    message = _LONG_TOKEN.sub("<redacted>", message)
    return message.encode("ascii", "replace").decode("ascii")[:MAX_MESSAGE_CHARS]


def _probe_lookup(client: Any, variant: Any, scorers: list[str]) -> dict[str, str | None]:
    """Look up a variant that should fail and describe what the service did."""
    try:
        result = client.query_variants([variant], requested_scorers=scorers, progress_bar=False)
    except Exception as error:  # the exception type is the measurement
        return {"type": type(error).__name__, "message": _sanitize(str(error))}
    rows = sum(data.n_obs for data in result.values())
    return {"type": None, "message": f"no exception; {rows} score rows returned"}


def _min_max(values: Any) -> tuple[float | None, float | None]:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return None, None
    return float(finite.min()), float(finite.max())


def _describe_scorer(name: str, metadata: Any, data: Any, n_variants: int) -> dict[str, Any]:
    """Describe one scorer; ``data`` is its AnnData, or None if nothing came back."""
    tracks = metadata.track_metadata
    raw_min, raw_max = _min_max(np.asarray(data.X)) if data is not None else (None, None)
    quantiles = data.layers.get("quantiles") if data is not None else None
    quantile_min, quantile_max = (
        _min_max(np.asarray(quantiles)) if quantiles is not None else (None, None)
    )
    return {
        "name": name,
        "is_signed": bool(metadata.is_signed),
        "n_tracks": int(data.n_vars) if data is not None else len(tracks),
        "var_columns": [str(column) for column in tracks.columns],
        "has_quantiles": quantiles is not None,
        "quantile_min": quantile_min,
        "quantile_max": quantile_max,
        "raw_min": raw_min,
        "raw_max": raw_max,
        "obs_per_variant": data.n_obs / n_variants if data is not None else 0.0,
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

    ``n_variants`` is capped at the number of SNVs in the probe window (96); each
    throughput entry records how many were looked up.
    """
    # Imported here so that loading this module does not import alphagenome.
    from alphagenome.data import genome

    metadata = client.scorer_metadata()
    scorers = list(metadata)

    interval = genome.Interval(PROBE_CHROMOSOME, PROBE_START, PROBE_START + PROBE_WIDTH)
    started = time.perf_counter()
    scores = client.query_interval(interval, requested_scorers=scorers, progress_bar=False)
    interval_seconds = time.perf_counter() - started

    # Gene-level scorers repeat a variant once per gene, and may have no rows at all.
    found = {str(v): v for data in scores.values() if data.n_obs for v in data.obs["variant"]}
    variants = sorted(
        found.values(), key=lambda v: (v.position, v.reference_bases, v.alternate_bases)
    )
    if not variants:
        raise RuntimeError("the interval query returned no variants")
    selected = variants[:n_variants]

    throughput: list[dict[str, Any]] = []
    for max_workers in workers:
        started = time.perf_counter()
        client.query_variants(
            selected, requested_scorers=scorers, progress_bar=False, max_workers=max_workers
        )
        seconds = time.perf_counter() - started
        throughput.append(
            {
                "max_workers": max_workers,
                "variants": len(selected),
                "seconds": seconds,
                "variants_per_s": len(selected) / max(seconds, 1e-9),
            }
        )

    # A 1 bp deletion and an SNV with a wrong REF, both built from the window's bases.
    ref_bases = {v.position: v.reference_bases for v in variants}
    position = min(p for p in ref_bases if p + 1 in ref_bases)
    anchor = ref_bases[position]
    deletion = genome.Variant(PROBE_CHROMOSOME, position, anchor + ref_bases[position + 1], anchor)
    wrong_ref, alt = [base for base in "ACGT" if base != anchor][:2]
    mismatch = genome.Variant(PROBE_CHROMOSOME, position, wrong_ref, alt)

    return {
        "package_version": version("alphagenome"),
        "scorers": [
            _describe_scorer(name, metadata[name], scores.get(name), len(variants))
            for name in scorers
        ],
        "avi_scorer": next((name for name in scorers if "avi" in name.lower()), None),
        "throughput": throughput,
        "interval_query": {"n_variants": len(variants), "seconds": interval_seconds},
        "missing_variant_error": _probe_lookup(client, mismatch, scorers),
        "indel_error": _probe_lookup(client, deletion, scorers),
        "bytes_per_variant": sum(_score_bytes(data) for data in scores.values()) / len(variants),
    }


def _positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Measure the AlphaGenome Atlas lookup service.")
    parser.add_argument("--out", required=True, help="path of the JSON report")
    parser.add_argument("--workers", type=_positive_int, nargs="+", default=list(DEFAULT_WORKERS))
    parser.add_argument("--n-variants", type=_positive_int, default=DEFAULT_N_VARIANTS)
    args = parser.parse_args(argv)

    api_key = os.environ.get(KEY_VARIABLE)
    if not api_key:
        print(f"ERROR: set the {KEY_VARIABLE} environment variable.", file=sys.stderr)
        return 2

    try:
        from alphagenome.atlas import atlas

        client = atlas.create(api_key, timeout=CHANNEL_TIMEOUT_S)
        report = build_report(client, workers=tuple(args.workers), n_variants=args.n_variants)
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    except Exception as error:  # no traceback: it could show paths or request metadata
        print(f"ERROR: {type(error).__name__}: {_sanitize(str(error))}", file=sys.stderr)
        return 1
    print("Report written.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
