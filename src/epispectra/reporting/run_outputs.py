r"""Per-run artifact writers (ResearcherC §E + §G acceptance criteria).

Every training run under v2.1 must produce four output files in the
run directory, in addition to the model artifact and the run_log entry:

* ``metrics.json`` — AUPRC / AUROC / ECE / Brier + per-tissue split sizes.
* ``predictions.parquet`` — one row per test variant with
  ``variant_id, tissue, label, prob_pos, prediction_set, set_size``.
* ``per_tissue_coverage.parquet`` — pass-through of the empirical-coverage
  table already computed during M3 evaluation.
* ``sanity_checks.json`` — flat list of all 11 sanity outcomes.

These give downstream tooling (and the markdown report generator)
single-file entry points, instead of relying on a tail-grep of
``manifests/run_log.md``.
"""

from __future__ import annotations

import json
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import polars as pl

from epispectra.util.logging import get_logger

_LOG = get_logger(__name__)

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]


def _json_safe(obj: Any) -> Any:
    """Recursively coerce numpy / dataclasses / paths to JSON-native types."""
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_json_safe(v) for v in obj]
    if is_dataclass(obj) and not isinstance(obj, type):
        return _json_safe(asdict(obj))
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.integer | np.floating):
        return obj.item()
    if isinstance(obj, Path):
        return str(obj)
    return obj


def write_metrics_json(
    metrics: dict[str, Any],
    path: Path,
) -> Path:
    """Persist scalar + per-tissue metrics as a JSON file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    safe = _json_safe(metrics)
    path.write_text(json.dumps(safe, indent=2, sort_keys=True), encoding="utf-8")
    _LOG.info("metrics.json written to %s", path)
    return path


def write_predictions_parquet(
    variant_ids: list[str] | npt.NDArray[Any],
    tissues: list[str] | npt.NDArray[Any],
    labels: IntArray,
    probs_pos: FloatArray,
    prediction_sets: npt.NDArray[np.bool_] | list[list[bool]] | list[set[int]] | None,
    path: Path,
) -> Path:
    r"""One row per test variant: variant_id, tissue, label, prob_pos, prediction_set, set_size.

    Supports three conformal prediction-set representations:
    1. None: non-conformal run.
    2. list[set[int]]: canonical set representation, e.g. {0}, {1}, {0, 1}.
    3. Boolean ndarray/list: either 1-D positive-class inclusion mask or 2-D class-inclusion matrix.
    """
    n = len(variant_ids)

    labels_list = np.asarray(labels, dtype=np.int64).tolist()
    probs_list = np.asarray(probs_pos, dtype=np.float64).tolist()
    tissues_list = list(tissues)
    variant_ids_list = list(variant_ids)

    if not (len(tissues_list) == len(labels_list) == len(probs_list) == n):
        raise ValueError(
            "Length mismatch among variant_ids, tissues, labels, and probs_pos: "
            f"variant_ids={n}, tissues={len(tissues_list)}, "
            f"labels={len(labels_list)}, probs_pos={len(probs_list)}"
        )

    if prediction_sets is None:
        set_size: list[int] = [0] * n
        sets_str: list[str] = ["{}"] * n

    else:
        # Case 1: canonical list[set[int]] or ndarray(object) containing sets.
        if isinstance(prediction_sets, list) and all(
            isinstance(s, (set, frozenset)) for s in prediction_sets
        ):
            if len(prediction_sets) != n:
                raise ValueError(
                    f"prediction_sets length mismatch: got {len(prediction_sets)}, expected {n}"
                )

            normalized_sets = [
                sorted(int(cls) for cls in pred_set)
                for pred_set in prediction_sets
            ]
            set_size = [len(pred_set) for pred_set in normalized_sets]
            sets_str = [
                "{" + ",".join(str(cls) for cls in pred_set) + "}"
                for pred_set in normalized_sets
            ]

        else:
            raw_arr = np.asarray(prediction_sets, dtype=object)

            if raw_arr.ndim == 1 and all(
                isinstance(s, (set, frozenset)) for s in raw_arr.tolist()
            ):
                if raw_arr.shape[0] != n:
                    raise ValueError(
                        f"prediction_sets length mismatch: got {raw_arr.shape[0]}, expected {n}"
                    )

                normalized_sets = [
                    sorted(int(cls) for cls in pred_set)
                    for pred_set in raw_arr.tolist()
                ]
                set_size = [len(pred_set) for pred_set in normalized_sets]
                sets_str = [
                    "{" + ",".join(str(cls) for cls in pred_set) + "}"
                    for pred_set in normalized_sets
                ]

            else:
                sets_arr = np.asarray(prediction_sets, dtype=bool)

                if sets_arr.ndim == 0:
                    if n != 1:
                        raise ValueError(
                            f"0-D prediction_sets is only valid for n=1, got n={n}"
                        )
                    sets_arr = sets_arr.reshape(1)

                if sets_arr.ndim == 1:
                    if sets_arr.shape[0] != n:
                        raise ValueError(
                            f"prediction_sets length mismatch: got {sets_arr.shape[0]}, expected {n}"
                        )

                    # 1-D mask is interpreted as positive-class inclusion.
                    set_size = sets_arr.astype(np.int64).tolist()
                    sets_str = ["{1}" if bool(x) else "{}" for x in sets_arr]

                elif sets_arr.ndim == 2:
                    if sets_arr.shape[0] != n:
                        raise ValueError(
                            f"prediction_sets row mismatch: got {sets_arr.shape[0]}, expected {n}"
                        )

                    set_size = sets_arr.sum(axis=1).astype(np.int64).tolist()
                    sets_str = [
                        "{" + ",".join(str(int(i)) for i in np.flatnonzero(row)) + "}"
                        for row in sets_arr
                    ]

                else:
                    raise ValueError(
                        f"prediction_sets must be None, list[set[int]], 1-D bool, or 2-D bool; "
                        f"got shape={sets_arr.shape}"
                    )

    df = pl.DataFrame(
        {
            "variant_id": variant_ids_list,
            "tissue": tissues_list,
            "label": labels_list,
            "prob_pos": probs_list,
            "prediction_set": sets_str,
            "set_size": set_size,
        }
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(path, compression="zstd")
    _LOG.info("predictions.parquet written to %s (n_rows=%d)", path, n)
    return path


def write_per_tissue_coverage_parquet(
    coverage_df: pl.DataFrame,
    path: Path,
) -> Path:
    """Pass-through writer for the already-computed coverage table."""
    path.parent.mkdir(parents=True, exist_ok=True)
    coverage_df.write_parquet(path, compression="zstd")
    _LOG.info("per_tissue_coverage.parquet written to %s", path)
    return path


def write_sanity_checks_json(
    report: Any,
    path: Path,
) -> Path:
    """Flatten a ``SanityReport`` into a JSON list of outcomes."""
    payload = [
        {
            "name": o.name,
            "status": o.status,
            "details": _json_safe(o.details),
        }
        for o in report.outcomes
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    _LOG.info("sanity_checks.json written to %s (n_outcomes=%d)", path, len(payload))
    return path


def write_all_run_outputs(
    outdir: Path,
    *,
    metrics: dict[str, Any],
    variant_ids: list[str] | npt.NDArray[Any],
    tissues: list[str] | npt.NDArray[Any],
    labels: IntArray,
    probs_pos: FloatArray,
    prediction_sets: npt.NDArray[np.bool_] | list[list[bool]] | None,
    coverage_df: pl.DataFrame,
    sanity_report: Any,
) -> dict[str, Path]:
    """One-call orchestrator that writes all four artifacts to ``outdir``."""
    outdir.mkdir(parents=True, exist_ok=True)
    return {
        "metrics": write_metrics_json(metrics, outdir / "metrics.json"),
        "predictions": write_predictions_parquet(
            variant_ids=variant_ids,
            tissues=tissues,
            labels=labels,
            probs_pos=probs_pos,
            prediction_sets=prediction_sets,
            path=outdir / "predictions.parquet",
        ),
        "coverage": write_per_tissue_coverage_parquet(
            coverage_df,
            outdir / "per_tissue_coverage.parquet",
        ),
        "sanity": write_sanity_checks_json(
            sanity_report,
            outdir / "sanity_checks.json",
        ),
    }
