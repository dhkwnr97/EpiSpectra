r"""
QC per-locus LD matrices produced for EpiSpectra/SuSiE-RSS.

Typical usage:
PYTHONPATH=. python scripts/ldmatrix/check_ldmtx_QC.py \
  --ld-dir epispectra_data/processed/ld_matrices/sle_1000g_eas_mac5_main_non_mhc \
  --threads 4 \
  --kappa 1e-3

Design principles:
  - Fail only on structural corruption: missing keys, wrong shape, non-finite values,
    non-correlation-like matrix, duplicate IDs, etc.
  - Treat high condition number / rank deficiency as a warning, not failure, because
    LD matrices often have p > n_ref and are therefore rank deficient by construction.
  - Emit a TSV and JSON summary suitable for reproducible reports.
"""

from __future__ import annotations

import os

# Keep QC predictable on shared servers. This must be set before importing NumPy.
INNER_THREADS = "1"
for _var in [
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
]:
    os.environ[_var] = INNER_THREADS

import csv
import json
import math
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import typer
from tqdm import tqdm

app = typer.Typer(no_args_is_help=True)


REQUIRED_KEYS = {"R", "z", "n_ref"}
RECOMMENDED_KEYS = {"variant_ids", "plink2_ids", "positions", "p_values", "eig_min", "eig_max", "cond"}


@dataclass
class QCRecord:
    file: str
    status: str
    reasons: str
    n_variants: int | None = None
    n_ref: int | None = None
    rank_deficient_expected: bool | None = None
    R_dtype: str | None = None
    R_memory_mb: float | None = None
    z_abs_max: float | None = None
    r_min: float | None = None
    r_max: float | None = None
    diag_max_abs_dev: float | None = None
    symmetry_max_abs_dev: float | None = None
    eig_min: float | None = None
    eig_max: float | None = None
    n_negative_eigs: int | None = None
    n_near_zero_eigs: int | None = None
    effective_rank_entropy: float | None = None
    cond: float | None = None
    recommended_kappa: float | None = None
    duplicate_variant_ids: int | None = None
    duplicate_plink2_ids: int | None = None
    positions_sorted: bool | None = None
    p_min: float | None = None
    p_max: float | None = None
    p_z_max_log10_diff: float | None = None


def _as_scalar_int(x: Any) -> int:
    arr = np.asarray(x)
    if arr.shape == ():
        return int(arr.item())
    if arr.size == 1:
        return int(arr.reshape(-1)[0])
    raise ValueError(f"Expected scalar integer-like array, got shape={arr.shape}")


def _count_duplicates(arr: np.ndarray) -> int:
    if arr is None:
        return 0
    if arr.size == 0:
        return 0
    return int(arr.size - np.unique(arr.astype(str)).size)


def _entropy_effective_rank(eig: np.ndarray, eps: float = 1e-12) -> float:
    """Entropy effective rank from nonnegative eigenvalues.

    This is a compact diagnostic of how many independent LD dimensions remain.
    It is not used as a hard pass/fail criterion.
    """
    vals = np.clip(eig.astype(np.float64), 0.0, None)
    total = float(vals.sum())
    if total <= eps:
        return 0.0
    p = vals / total
    p = p[p > eps]
    return float(np.exp(-(p * np.log(p)).sum()))


def _p_from_z_two_sided(z: np.ndarray) -> np.ndarray:
    """Two-sided normal p-value from z using erfc; no SciPy dependency."""
    # p = erfc(|z| / sqrt(2)). np.vectorize is acceptable for QC-scale arrays.
    f = np.vectorize(lambda v: math.erfc(abs(float(v)) / math.sqrt(2.0)), otypes=[float])
    return f(z)


def _qc_one_npz(
    path: Path,
    diag_tol: float,
    symmetry_tol: float,
    corr_tol: float,
    psd_neg_tol: float,
    near_zero_eig_tol: float,
    cond_threshold: float,
    kappa: float,
    check_pz: bool,
) -> QCRecord:
    reasons: list[str] = []
    fail: list[str] = []
    warn: list[str] = []

    try:
        x = np.load(path, allow_pickle=False)
    except Exception as exc:
        return QCRecord(file=path.name, status="FAIL", reasons=f"np_load_failed:{exc}")

    try:
        keys = set(x.files)
        missing = REQUIRED_KEYS - keys
        if missing:
            return QCRecord(file=path.name, status="FAIL", reasons=f"missing_required_keys:{sorted(missing)}")

        missing_recommended = RECOMMENDED_KEYS - keys
        if missing_recommended:
            warn.append(f"missing_recommended_keys:{sorted(missing_recommended)}")

        R = np.asarray(x["R"])
        z = np.asarray(x["z"])
        n_ref = _as_scalar_int(x["n_ref"])

        rec = QCRecord(
            file=path.name,
            status="UNKNOWN",
            reasons="",
            n_ref=n_ref,
            R_dtype=str(R.dtype),
            R_memory_mb=float(R.nbytes / (1024**2)),
        )

        if R.ndim != 2 or R.shape[0] != R.shape[1]:
            rec.status = "FAIL"
            rec.reasons = f"bad_R_shape:{R.shape}"
            return rec

        n = int(R.shape[0])
        rec.n_variants = n
        rec.rank_deficient_expected = bool(n > n_ref)

        if z.ndim != 1 or z.shape[0] != n:
            rec.status = "FAIL"
            rec.reasons = f"z_shape_mismatch:R={R.shape},z={z.shape}"
            return rec

        if n < 2:
            fail.append("too_few_variants")

        if not np.isfinite(R).all():
            fail.append("R_nonfinite")
        if not np.isfinite(z).all():
            fail.append("z_nonfinite")
        if fail:
            rec.status = "FAIL"
            rec.reasons = ";".join(fail)
            return rec

        R64 = R.astype(np.float64, copy=False)
        z64 = z.astype(np.float64, copy=False)
        rec.z_abs_max = float(np.max(np.abs(z64))) if z64.size else None

        diag = np.diag(R64)
        rec.diag_max_abs_dev = float(np.max(np.abs(diag - 1.0)))
        if rec.diag_max_abs_dev > diag_tol:
            fail.append(f"diag_not_one:max_abs_dev={rec.diag_max_abs_dev:.3g}")

        rec.symmetry_max_abs_dev = float(np.max(np.abs(R64 - R64.T)))
        if rec.symmetry_max_abs_dev > symmetry_tol:
            fail.append(f"not_symmetric:max_abs_dev={rec.symmetry_max_abs_dev:.3g}")

        rec.r_min = float(np.min(R64))
        rec.r_max = float(np.max(R64))
        if rec.r_min < -1.0 - corr_tol or rec.r_max > 1.0 + corr_tol:
            fail.append(f"correlation_out_of_range:min={rec.r_min:.6g},max={rec.r_max:.6g}")

        if "variant_ids" in keys:
            rec.duplicate_variant_ids = _count_duplicates(np.asarray(x["variant_ids"]))
            if rec.duplicate_variant_ids:
                fail.append(f"duplicate_variant_ids:{rec.duplicate_variant_ids}")

        if "plink2_ids" in keys:
            rec.duplicate_plink2_ids = _count_duplicates(np.asarray(x["plink2_ids"]))
            if rec.duplicate_plink2_ids:
                fail.append(f"duplicate_plink2_ids:{rec.duplicate_plink2_ids}")

        if "positions" in keys:
            positions = np.asarray(x["positions"])
            if positions.shape[0] != n:
                fail.append(f"positions_shape_mismatch:{positions.shape}")
            else:
                rec.positions_sorted = bool(np.all(np.diff(positions.astype(np.int64)) >= 0))
                if not rec.positions_sorted:
                    warn.append("positions_not_sorted")

        if "p_values" in keys:
            p_values = np.asarray(x["p_values"], dtype=np.float64)
            if p_values.shape[0] != n:
                fail.append(f"p_values_shape_mismatch:{p_values.shape}")
            elif not np.isfinite(p_values).all():
                fail.append("p_values_nonfinite")
            else:
                rec.p_min = float(p_values.min())
                rec.p_max = float(p_values.max())
                if rec.p_min < 0.0 or rec.p_max > 1.0:
                    fail.append(f"p_values_out_of_range:min={rec.p_min},max={rec.p_max}")
                if check_pz:
                    # Compare on -log10 scale, capped to avoid inf from extremely small p-values.
                    p_from_z = np.clip(_p_from_z_two_sided(z64), 1e-300, 1.0)
                    p_obs = np.clip(p_values, 1e-300, 1.0)
                    diff = np.abs(-np.log10(p_from_z) - (-np.log10(p_obs)))
                    rec.p_z_max_log10_diff = float(np.nanmax(diff))
                    if rec.p_z_max_log10_diff > 2.0:
                        warn.append(f"p_z_large_log10_diff:max={rec.p_z_max_log10_diff:.3g}")

        if fail:
            rec.status = "FAIL"
            rec.reasons = ";".join(fail + warn)
            return rec

        # Eigen QC: correlation matrices should be PSD, but p > n_ref implies
        # rank deficiency by construction. We classify this as regularization need.
        try:
            eig = np.linalg.eigvalsh(R64)
            rec.eig_min = float(eig[0])
            rec.eig_max = float(eig[-1])
            rec.n_negative_eigs = int(np.sum(eig < -psd_neg_tol))
            rec.n_near_zero_eigs = int(np.sum(eig <= near_zero_eig_tol))
            rec.effective_rank_entropy = _entropy_effective_rank(eig)

            denom = max(rec.eig_min, 1e-12)
            rec.cond = float(rec.eig_max / denom) if rec.eig_max is not None else None

            if rec.eig_min < -psd_neg_tol:
                warn.append(f"not_psd_within_tol:eig_min={rec.eig_min:.3g}")

            needs_regularization = (
                rec.rank_deficient_expected
                or rec.eig_min < kappa
                or (rec.cond is not None and rec.cond >= cond_threshold)
            )
            if needs_regularization:
                rec.recommended_kappa = float(max(kappa, -rec.eig_min + kappa if rec.eig_min < 0 else kappa))
                warn.append("needs_ridge_regularization")
            else:
                rec.recommended_kappa = 0.0

        except Exception as exc:
            rec.status = "FAIL"
            rec.reasons = f"eigvalsh_failed:{exc}"
            return rec

        if warn:
            rec.status = "WARN"
            rec.reasons = ";".join(warn)
        else:
            rec.status = "PASS"
            rec.reasons = "ok"
        return rec

    finally:
        try:
            x.close()
        except Exception:
            pass


def _write_tsv(path: Path, records: list[QCRecord]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(QCRecord.__dataclass_fields__.keys())
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        for r in records:
            writer.writerow(asdict(r))


@app.command()
def main(
    ld_dir: Path = typer.Option(
        Path("epispectra_data/processed/ld_matrices"),
        "--ld-dir",
        help="Directory containing per-locus .npz LD matrices.",
    ),
    out_tsv: Path | None = typer.Option(
        None,
        "--out-tsv",
        help="QC TSV output. Default: <ld-dir>/ld_matrix_qc_summary.tsv",
    ),
    out_json: Path | None = typer.Option(
        None,
        "--out-json",
        help="QC JSON summary output. Default: <ld-dir>/ld_matrix_qc_summary.json",
    ),
    threads: int = typer.Option(
        1,
        "--threads",
        help="Parallel QC workers. Eigen-decomposition is memory-heavy; keep modest.",
    ),
    diag_tol: float = typer.Option(1e-5, "--diag-tol", help="Allowed max |diag(R)-1|."),
    symmetry_tol: float = typer.Option(1e-5, "--symmetry-tol", help="Allowed max |R-R.T|."),
    corr_tol: float = typer.Option(1e-5, "--corr-tol", help="Allowed excess beyond [-1, 1]."),
    psd_neg_tol: float = typer.Option(
        1e-4,
        "--psd-neg-tol",
        help="Eigenvalues below -tol are reported as PSD warnings.",
    ),
    near_zero_eig_tol: float = typer.Option(
        1e-8,
        "--near-zero-eig-tol",
        help="Threshold for counting near-zero eigenvalues.",
    ),
    cond_threshold: float = typer.Option(
        1e6,
        "--cond-threshold",
        help="Condition number threshold for regularization warning.",
    ),
    kappa: float = typer.Option(
        1e-3,
        "--kappa",
        help="Default ridge value recommended for SuSiE-RSS: R <- R + kappa * I.",
    ),
    check_pz: bool = typer.Option(
        False,
        "--check-pz",
        help="Optionally check p_values consistency with z on -log10 scale.",
    ),
) -> None:
    paths = sorted(ld_dir.glob("*.npz"))
    out_tsv = out_tsv or (ld_dir / "ld_matrix_qc_summary.tsv")
    out_json = out_json or (ld_dir / "ld_matrix_qc_summary.json")

    print("ld_dir:", ld_dir)
    print("n_loci_npz:", len(paths))
    print("out_tsv:", out_tsv)
    print("out_json:", out_json)
    print("threads:", threads)

    if not paths:
        raise SystemExit(f"ERROR: no .npz files found under {ld_dir}")

    records: list[QCRecord] = []
    kwargs = dict(
        diag_tol=diag_tol,
        symmetry_tol=symmetry_tol,
        corr_tol=corr_tol,
        psd_neg_tol=psd_neg_tol,
        near_zero_eig_tol=near_zero_eig_tol,
        cond_threshold=cond_threshold,
        kappa=kappa,
        check_pz=check_pz,
    )

    if threads <= 1:
        for p in tqdm(paths, desc="QC LD matrices", unit="locus"):
            records.append(_qc_one_npz(p, **kwargs))
    else:
        with ProcessPoolExecutor(max_workers=threads) as ex:
            futs = {ex.submit(_qc_one_npz, p, **kwargs): p for p in paths}
            for fut in tqdm(as_completed(futs), total=len(futs), desc="QC LD matrices", unit="locus"):
                records.append(fut.result())
        records.sort(key=lambda r: r.file)

    _write_tsv(out_tsv, records)

    counts: dict[str, int] = {}
    for r in records:
        counts[r.status] = counts.get(r.status, 0) + 1

    n_fail = counts.get("FAIL", 0)
    n_warn = counts.get("WARN", 0)
    n_pass = counts.get("PASS", 0)

    n_variants = [r.n_variants for r in records if r.n_variants is not None]
    eig_min_vals = [r.eig_min for r in records if r.eig_min is not None]
    cond_vals = [r.cond for r in records if r.cond is not None]

    summary = {
        "ld_dir": str(ld_dir),
        "n_loci_npz": len(paths),
        "status_counts": counts,
        "thresholds": {
            "diag_tol": diag_tol,
            "symmetry_tol": symmetry_tol,
            "corr_tol": corr_tol,
            "psd_neg_tol": psd_neg_tol,
            "near_zero_eig_tol": near_zero_eig_tol,
            "cond_threshold": cond_threshold,
            "kappa": kappa,
        },
        "n_variants_min": min(n_variants) if n_variants else None,
        "n_variants_median": float(np.median(n_variants)) if n_variants else None,
        "n_variants_max": max(n_variants) if n_variants else None,
        "eig_min_min": float(np.min(eig_min_vals)) if eig_min_vals else None,
        "eig_min_median": float(np.median(eig_min_vals)) if eig_min_vals else None,
        "cond_max": float(np.max(cond_vals)) if cond_vals else None,
        "out_tsv": str(out_tsv),
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")

    print("\nQC summary")
    print(json.dumps(summary, indent=2, ensure_ascii=False))

    if n_fail:
        print("\nFAIL examples:")
        for r in [x for x in records if x.status == "FAIL"][:10]:
            print(asdict(r))
        raise SystemExit(1)

    if n_warn:
        print("\nWARN interpretation:")
        print("- WARN is expected when n_variants > n_ref or condition number is high.")
        print(f"- Keep these loci, but run SuSiE-RSS with ridge regularization, e.g. R <- R + {kappa} * I.")
        print("- Inspect the TSV for eig_min, cond, and recommended_kappa per locus.")

    if n_pass:
        print(f"\nPASS loci: {n_pass}")

    raise SystemExit(0)


if __name__ == "__main__":
    app()
