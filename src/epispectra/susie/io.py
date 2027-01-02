r"""Persist + reload SuSiE-RSS per-locus fits for v0.3.1 P2 audit and feature merge.

Two artifacts per producer run:

1. **fits.parquet** — one row per variant with all the fields a downstream
   feature-assembly step needs (``finemap__pip``, ``finemap__cs_id``,
   ``finemap__posterior_beta``, ...).
2. **ld/{locus_id}.npz** — sidecar per-locus LD matrix + ``n_ref`` +
   panel label, persisted alongside ``fits.parquet`` so the sanity input
   assembler can re-load the matrix for the P2 condition-number audit
   without re-running R.

The producer (``scripts/compute_susie_rss_fits.py``) wraps ``SusieRssBridge``;
this module is purely the IO layer that lets the rest of the pipeline consume
the bridge's outputs without re-running R.

GPW (L1b) reads ``posterior_beta`` and ``pip`` from this parquet to compute
its wavelet features per ``docs/v3_02 §2.2``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import polars as pl

from epispectra.susie.schema import FineMapResult
from epispectra.util.logging import get_logger

_LOG = get_logger(__name__)

FloatArray = npt.NDArray[np.float64]


_FITS_PARQUET_SCHEMA: dict[str, pl.DataType] = {
    "variant_id": pl.Utf8(),
    "locus_id": pl.Utf8(),
    "finemap__pip": pl.Float64(),
    "finemap__posterior_beta": pl.Float64(),
    "finemap__cs_id": pl.Int64(),
    "finemap__cs_size": pl.Int64(),
    "finemap__n_credible_sets": pl.Int64(),
    "finemap__coverage": pl.Float64(),
    "finemap__L_SuSiE": pl.Int64(),
    "finemap__ld_panel": pl.Utf8(),
    "finemap__n_ref": pl.Int64(),
    "finemap__kappa": pl.Float64(),
    "finemap__fallback_used": pl.Utf8(),
}


def _flatten_result(result: FineMapResult, locus_id: str) -> list[dict[str, object]]:
    """Return one dict per variant in ``result.variant_ids``."""
    cs_sizes = list(result.cs_size)
    n = len(result.variant_ids)

    if len(cs_sizes) != n:
        raise ValueError(
            f"cs_size length mismatch for {locus_id}: cs_size={len(cs_sizes)}, variants={n}"
        )
    if len(result.pip) != n or len(result.cs_id) != n or len(result.posterior_beta) != n:
        raise ValueError(
            f"SuSiE-RSS vector length mismatch for {locus_id}: "
            f"pip={len(result.pip)}, cs_id={len(result.cs_id)}, "
            f"posterior_beta={len(result.posterior_beta)}, variants={n}"
        )

    rows: list[dict[str, object]] = []
    for i, vid in enumerate(result.variant_ids):
        rows.append(
            {
                "variant_id": vid,
                "locus_id": locus_id,
                "finemap__pip": float(result.pip[i]),
                "finemap__posterior_beta": float(result.posterior_beta[i]),
                "finemap__cs_id": int(result.cs_id[i]),
                "finemap__cs_size": int(cs_sizes[i]),
                "finemap__n_credible_sets": int(result.n_credible_sets),
                "finemap__coverage": float(result.coverage),
                "finemap__L_SuSiE": int(result.L_SuSiE),
                "finemap__ld_panel": str(result.ld_panel),
                "finemap__n_ref": int(result.n_ref),
                "finemap__kappa": float(result.kappa),
                "finemap__fallback_used": str(result.fallback_used) if result.fallback_used else "",
            }
        )
    return rows


def write_finemap_fits(
    fits: list[tuple[str, FineMapResult, FloatArray]],
    out_parquet: Path,
    sidecar_dir: Path,
) -> Path:
    """Write the per-variant parquet + per-locus LD sidecars.

    Parameters
    ----------
    fits:
        ``[(locus_id, FineMapResult, ld_matrix), ...]``.  The LD matrix is
        the one actually fed to ``SusieRssBridge.fit`` (after any P2
        regularization), so the sanity audit reads the right object.
    out_parquet:
        Final parquet target.
    sidecar_dir:
        Directory for per-locus ``{locus_id}.npz`` files.
    """
    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    sidecar_dir.mkdir(parents=True, exist_ok=True)

    all_rows: list[dict[str, object]] = []
    for locus_id, result, ld in fits:
        all_rows.extend(_flatten_result(result, locus_id))
        np.savez(
            sidecar_dir / f"{locus_id}.npz",
            R=np.asarray(ld, dtype=np.float64),
            n_ref=np.int64(result.n_ref),
            panel=np.array(str(result.ld_panel)),
            kappa=np.float64(result.kappa),
        )

    df = pl.DataFrame(all_rows, schema=_FITS_PARQUET_SCHEMA)
    df.write_parquet(out_parquet, compression="zstd")
    _LOG.info(
        "wrote %d SuSiE-RSS rows -> %s + %d sidecars under %s",
        df.height,
        out_parquet,
        len(fits),
        sidecar_dir,
    )
    return out_parquet


def load_finemap_fits(path: Path) -> dict[str, dict[str, Any]]:
    """Return ``{variant_id: row_dict}`` for fast in-loop merge."""
    df = pl.read_parquet(path, glob=False)
    out: dict[str, dict[str, Any]] = {}
    for row in df.iter_rows(named=True):
        out[str(row["variant_id"])] = dict(row)
    return out


def load_finemap_locus_posteriors(path: Path) -> dict[str, dict[str, list[Any]]]:
    """Return ``{locus_id: {"variant_ids": [...], "pip": [...], "posterior_beta": [...]}}``.

    Consumed by GPW (L1b): it needs the full per-locus posterior signal vectors,
    not just per-variant scalars, to apply the db4 DWT over the fine-mapped
    region.  Variants within each locus are emitted in the order they appear
    in the parquet (the same order SuSiE-RSS processed them).
    """
    df = pl.read_parquet(path, glob=False)
    out: dict[str, dict[str, list[Any]]] = {}
    for row in df.iter_rows(named=True):
        locus = str(row["locus_id"])
        bucket = out.setdefault(
            locus,
            {"variant_ids": [], "pip": [], "posterior_beta": []},
        )
        bucket["variant_ids"].append(str(row["variant_id"]))
        bucket["pip"].append(float(row["finemap__pip"]))
        bucket["posterior_beta"].append(float(row["finemap__posterior_beta"]))
    return out


def rebuild_finemap_result_from_row(row: dict[str, Any]) -> FineMapResult:
    """Reconstruct a single-variant ``FineMapResult`` from a parquet row.

    This is what ``compute_features_for_all_variants.py`` calls per-variant
    so that ``assemble_feature_dict(finemap_result=...)`` receives a valid
    Pydantic object even though the original ``FineMapResult`` covered the
    whole locus.
    """
    fallback = row.get("finemap__fallback_used") or None
    if fallback == "":
        fallback = None
    return FineMapResult(
        variant_ids=[str(row["variant_id"])],
        pip=[float(row["finemap__pip"])],
        posterior_beta=[float(row["finemap__posterior_beta"])],
        cs_id=[int(row["finemap__cs_id"])],
        cs_size=[int(row["finemap__cs_size"])],
        n_credible_sets=int(row.get("finemap__n_credible_sets", 0)),
        coverage=float(row["finemap__coverage"]),
        L_SuSiE=int(row["finemap__L_SuSiE"]),
        ld_panel=str(row["finemap__ld_panel"]),
        n_ref=int(row["finemap__n_ref"]),
        kappa=float(row["finemap__kappa"]),
        fallback_used=fallback,
    )


def load_largest_ld_matrix(
    fits_parquet: Path,
) -> tuple[FloatArray, int, str] | None:
    """Pick the largest-locus LD matrix from the sidecar dir.

    Convention: the sidecar dir is ``fits_parquet.parent / "ld"``.  The
    largest locus has the strongest condition-number signal; reporting one
    matrix is enough for the P2 audit (not per-locus).
    """
    if not fits_parquet.exists():
        return None
    sidecar_dir = fits_parquet.parent / "ld"
    if not sidecar_dir.exists():
        return None
    best: tuple[int, Path] | None = None
    for npz_path in sidecar_dir.glob("*.npz"):
        with np.load(npz_path) as data:
            n = int(data["R"].shape[0])
        if best is None or n > best[0]:
            best = (n, npz_path)
    if best is None:
        return None
    with np.load(best[1]) as data:
        R = np.asarray(data["R"], dtype=np.float64)
        n_ref = int(data["n_ref"])
        panel = str(data["panel"])
    return R, n_ref, panel
