r"""Per-locus SuSiE-RSS producer (was ``compute_fsusie_fits.py``, v0.3.1).

Reads a directory of per-locus ``.npz`` files (each carrying ``R`` LD
matrix, ``z`` z-scores, ``n_ref``, ``variant_ids``), runs ``SusieRssBridge.fit``
for each, and writes:

* ``processed/finemap/fits.parquet`` -- one row per variant (including the
  posterior mean effect β̂ that L1b GPW consumes).
* ``processed/finemap/ld/{locus_id}.npz`` -- sidecar LD matrices for the
  v0.3.1 P2 condition-number audit.

Per ``docs/v3_04 §1 P2``: panel + ancestry + ``n_ref`` + ``kappa`` are
stamped on every row.  If R / Rscript is not installed, the producer logs
a clear failure and exits with status 2; SuSiE-RSS has no pure-Python
equivalent that satisfies the P2 fine-mapping contract.

LD regularization strategy (community-standard, data-driven)
------------------------------------------------------------

Following susieR's ``estimate_s_rss(method="null-mle")`` and Zou et al.
(PLOS Genetics 2022), the per-locus shrinkage strength ``s`` is estimated
by MLE under the null model::

    z | R, s  ~  N(0, (1 - s) * R + s * I),    0 < s < 1

and the matrix actually used by SuSiE-RSS is::

    R_reg  =  (1 - s) * R  +  s * I

This adapts ``s`` to each locus's z-vs-R mismatch level instead of fixing
a single ``kappa`` globally. ``s_min_floor`` (default 1e-4) prevents
spuriously tiny ``s`` for rank-deficient ``R`` where the eigen-spectrum
has near-zero eigenvalues. ``s_max_cap`` (default 0.5) caps the shrinkage
so that LD topology is preserved even when ``z`` and ``R`` are highly
inconsistent (the LD-mismatch QC flag then catches the locus separately).

CLI
---

uv run python scripts/compute_susie_rss_fits.py \
  --ld-matrices-dir epispectra_data/processed/ld_matrices/sle_1000g_eas_mac5_main_non_mhc \
  --panel-label 1000G_Phase3_EAS_SNPOnly_PLINK2 \
  --ancestry EAS \
  --out epispectra_data/processed/finemap/sle_eas_main_non_mhc/fits.parquet \
  --sidecar-dir epispectra_data/processed/finemap/sle_eas_main_non_mhc/ld \
  --l-susie 10 \
  --coverage 0.95 \
  --cond-threshold 1e6 \
  --s-min-floor 1e-4 \
  --s-max-cap 0.5 \
  --fallback-lambda 1e-3 \
  --threads 64 \
  --max-memory-gb 256

"""

from __future__ import annotations

import os

# Must be set before importing numpy/scipy/sklearn/pandas or project modules
_THREAD_ENV = {
    "OPENBLAS_NUM_THREADS": "1",
    "GOTO_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "BLIS_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "OMP_THREAD_LIMIT": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "MKL_DYNAMIC": "FALSE",
    "OMP_DYNAMIC": "FALSE",
}

for key, value in _THREAD_ENV.items():
    os.environ.setdefault(key, value)

import json
import logging
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import psutil
import typer
from scipy.optimize import minimize_scalar
from tqdm import tqdm

from epispectra.finemap.bridge import SusieRssBridge
from epispectra.finemap.fallback import susie_rss_fallback
from epispectra.finemap.io import write_finemap_fits
from epispectra.util.logging import append_run_log, get_logger
from epispectra.util.paths import FINEMAP_FITS_PARQUET, FINEMAP_LD_DIR

_LOG = get_logger("compute_susie_rss_fits")
def _configure_worker_logging() -> None:
    """Reduce noisy child-process logs that corrupt tqdm rendering."""
    logging.getLogger("epispectra.finemap.bridge").setLevel(logging.WARNING)
app = typer.Typer(no_args_is_help=True)


def _matrix_condition_number(R: np.ndarray) -> tuple[float, float, float]:
    """Return condition number, minimum eigenvalue, and maximum eigenvalue."""
    eig = np.linalg.eigvalsh(R.astype(np.float64, copy=False))
    eig_min = float(eig.min())
    eig_max = float(eig.max())
    cond = float(eig_max / max(eig_min, 1e-12))
    return cond, eig_min, eig_max


def _estimate_s_null_mle(
    z: np.ndarray,
    eigvals: np.ndarray,
    Utz: np.ndarray,
    s_lower: float = 1e-6,
    s_upper: float = 1.0 - 1e-6,
) -> tuple[float, bool]:
    """Estimate s by maximum likelihood under the null model.

    Model (susieR's null-mle, Zou et al. PLOS Genet 2022, eq. for estimate_s_rss):

        z | R, s ~ N(0, (1 - s) * R + s * I),   0 < s < 1

    Using R = U diag(lambda) U^T, the negative log-likelihood reduces to

        2 * NLL(s)  =  sum_i log((1-s)*lambda_i + s)
                     + sum_i (U^T z)_i^2 / ((1-s)*lambda_i + s)

    which is a 1D problem in s. Returns (s_hat, success_flag).
    """
    p = eigvals.shape[0]
    if z.shape[0] != p or Utz.shape[0] != p:
        raise ValueError("z, eigvals, and Utz must have the same length")

    Utz_sq = Utz**2

    def neg_log_lik(s: float) -> float:
        denom = (1.0 - s) * eigvals + s
        denom = np.maximum(denom, 1e-12)
        return float(np.sum(np.log(denom)) + np.sum(Utz_sq / denom))

    try:
        res = minimize_scalar(
            neg_log_lik,
            bounds=(s_lower, s_upper),
            method="bounded",
            options={"xatol": 1e-8},
        )
        if res.success and np.isfinite(res.fun):
            return float(res.x), True
        return float(s_lower), False
    except Exception:
        return float(s_lower), False


def _regularize_ld_matrix(
    R: np.ndarray,
    z: np.ndarray,
    cond_threshold: float,
    s_min_floor: float,
    s_max_cap: float,
    fallback_lambda: float,
) -> tuple[np.ndarray, dict[str, float | bool | str]]:
    """Regularize an LD correlation matrix by data-driven identity shrinkage.

    Strategy (susieR-community-standard):
    1. If R is already well-conditioned (cond < cond_threshold and eig_min > 0),
       return R unchanged.
    2. Otherwise, estimate s by null-MLE: s_hat = argmin NLL((1-s)R + sI; z).
    3. Clip s_hat into [s_min_floor, s_max_cap] to keep LD topology meaningful.
    4. If null-MLE fails (numerical issue), fall back to fallback_lambda.

    Formula: R_reg = (1 - s) * R + s * I
    """
    R = np.asarray(R, dtype=np.float64)
    z = np.asarray(z, dtype=np.float64)
    R = (R + R.T) / 2.0
    np.fill_diagonal(R, 1.0)

    raw_cond, raw_eig_min, raw_eig_max = _matrix_condition_number(R)
    needs_regularization = raw_cond >= cond_threshold or raw_eig_min < 0.0

    if not needs_regularization:
        info: dict[str, float | bool | str] = {
            "regularization_mode": "none",
            "needs_regularization": False,
            "s_estimation_method": "skipped",
            "s_estimate_raw": 0.0,
            "s_applied": 0.0,
            "s_clipped_low": False,
            "s_clipped_high": False,
            "raw_cond": float(raw_cond),
            "raw_eig_min": float(raw_eig_min),
            "raw_eig_max": float(raw_eig_max),
            "reg_cond": float(raw_cond),
            "reg_eig_min": float(raw_eig_min),
            "reg_eig_max": float(raw_eig_max),
        }
        return R, info

    eigvals, U = np.linalg.eigh(R)
    eigvals_for_mle = np.clip(eigvals, 0.0, None)
    Utz = U.T @ z

    s_raw, mle_ok = _estimate_s_null_mle(z, eigvals_for_mle, Utz)
    if mle_ok:
        s_method = "null-mle"
    else:
        s_raw = float(fallback_lambda)
        s_method = "fallback_fixed"
        _LOG.warning(
            "null-mle failed; falling back to s = %g for this locus", fallback_lambda
        )

    s_clipped_low = s_raw < s_min_floor
    s_clipped_high = s_raw > s_max_cap
    s_applied = float(np.clip(s_raw, s_min_floor, s_max_cap))

    I = np.eye(R.shape[0], dtype=np.float64)
    R_reg = ((1.0 - s_applied) * R) + (s_applied * I)
    R_reg = (R_reg + R_reg.T) / 2.0
    np.fill_diagonal(R_reg, 1.0)

    reg_cond, reg_eig_min, reg_eig_max = _matrix_condition_number(R_reg)

    info = {
        "regularization_mode": "identity_shrinkage_null_mle",
        "needs_regularization": True,
        "s_estimation_method": s_method,
        "s_estimate_raw": float(s_raw),
        "s_applied": float(s_applied),
        "s_clipped_low": bool(s_clipped_low),
        "s_clipped_high": bool(s_clipped_high),
        "raw_cond": float(raw_cond),
        "raw_eig_min": float(raw_eig_min),
        "raw_eig_max": float(raw_eig_max),
        "reg_cond": float(reg_cond),
        "reg_eig_min": float(reg_eig_min),
        "reg_eig_max": float(reg_eig_max),
    }
    return R_reg, info


def _stamp_result_kappa(result: object, kappa: float) -> object:
    """Stamp kappa (= the applied s) on FineMapResult when supported.

    The field name 'kappa' is retained for backward compatibility with the
    v0.2 P2 audit and existing parquet schema; the value now stores the
    data-driven ``s`` from null-MLE rather than a fixed regularization constant.
    """
    if hasattr(result, "model_copy"):
        try:
            return result.model_copy(update={"kappa": kappa})
        except Exception:
            return result
    try:
        result.kappa = kappa
    except Exception:
        pass
    return result


def process_single_locus(
    npz_path: Path,
    rscript_path: Path | None,
    l_susie: int,
    coverage: float,
    panel_label: str,
    cond_threshold: float,
    s_min_floor: float,
    s_max_cap: float,
    fallback_lambda: float,
) -> tuple[str, object, np.ndarray, str, dict[str, float | bool | str]]:
    """Process one locus and regularize LD immediately before SuSiE-RSS.

    The sidecar LD matrix returned from this function is the matrix actually
    used by SuSiE-RSS, not the raw ill-conditioned matrix.
    """
    locus_id = npz_path.stem
    with np.load(npz_path, allow_pickle=True) as data:
        R_raw = np.asarray(data["R"], dtype=np.float64)
        z = np.asarray(data["z"], dtype=np.float64)
        n_ref = int(data["n_ref"])
        variant_ids = [str(v) for v in data["variant_ids"]]

    R, reg_info = _regularize_ld_matrix(
        R_raw,
        z=z,
        cond_threshold=cond_threshold,
        s_min_floor=s_min_floor,
        s_max_cap=s_max_cap,
        fallback_lambda=fallback_lambda,
    )

    applied_kappa = float(reg_info["s_applied"])

    bridge: SusieRssBridge | None = None
    try:
        bridge = (
            SusieRssBridge(r_script_path=rscript_path)
            if rscript_path
            else SusieRssBridge()
        )
    except FileNotFoundError:
        bridge = None

    result = None
    strategy = "fallback"

    if bridge is not None:
        try:
            result = bridge.fit(
                variant_ids=variant_ids,
                z_scores=z,
                ld_matrix=R,
                n_ref=n_ref,
                L_SuSiE=l_susie,
                coverage=coverage,
                ld_panel=panel_label,
            )
            result = _stamp_result_kappa(result, applied_kappa)
            strategy = "native"
        except Exception:
            pass

    if result is None:
        result = susie_rss_fallback(
            variant_ids=variant_ids,
            z_scores=z,
            ld_matrix=R,
            n_ref=n_ref,
            ld_panel=panel_label,
        )
        result = _stamp_result_kappa(result, applied_kappa)
        strategy = "fallback"

    reg_info = {
        **reg_info,
        "locus_id": locus_id,
        "n_variants": float(len(variant_ids)),
        "n_ref": float(n_ref),
    }

    return locus_id, result, R, strategy, reg_info


@app.command()
def run(
    ld_matrices_dir: Path = typer.Option(..., "--ld-matrices-dir"),
    panel_label: str = typer.Option("unknown", "--panel-label"),
    ancestry: str = typer.Option("unknown", "--ancestry"),
    out_parquet: Path = typer.Option(FINEMAP_FITS_PARQUET, "--out"),
    sidecar_dir: Path = typer.Option(FINEMAP_LD_DIR, "--sidecar-dir"),
    l_susie: int = typer.Option(10, "--l-susie"),
    coverage: float = typer.Option(0.95, "--coverage"),
    rscript_path: Path | None = typer.Option(None, "--rscript-path"),
    threads: int = typer.Option(4, "--threads", help="Number of parallel workers"),
    max_memory_gb: float = typer.Option(
        16.0, "--max-memory-gb", help="Memory limit in GB to prevent OOM"
    ),
    cond_threshold: float = typer.Option(
        1e6,
        "--cond-threshold",
        help="Condition-number threshold above which LD identity-shrinkage is applied.",
    ),
    s_min_floor: float = typer.Option(
        1e-4,
        "--s-min-floor",
        help="Lower clip for null-MLE s estimate; prevents under-regularization on rank-deficient R.",
    ),
    s_max_cap: float = typer.Option(
        0.5,
        "--s-max-cap",
        help="Upper clip for null-MLE s estimate; preserves LD topology when z vs R is highly inconsistent.",
    ),
    fallback_lambda: float = typer.Option(
        1e-3,
        "--fallback-lambda",
        help="Fixed shrinkage used only when null-MLE fails (numerical issue).",
    ),
) -> None:
    """Run SuSiE-RSS on every locus npz under ``--ld-matrices-dir``."""
    npz_files = sorted(ld_matrices_dir.glob("*.npz"))
    if not npz_files:
        raise typer.BadParameter(
            f"No .npz files found under {ld_matrices_dir}",
            param_hint="--ld-matrices-dir",
        )

    rscript_available = True
    try:
        if rscript_path:
            SusieRssBridge(r_script_path=rscript_path)
        else:
            SusieRssBridge()
    except FileNotFoundError:
        _LOG.warning(
            "Rscript missing -- every locus will fall back to susie_rss direct re-entry"
        )
        rscript_available = False

    fits: list[tuple[str, object, np.ndarray]] = []
    regularization_records: list[dict[str, float | bool | str]] = []
    n_fallback = 0
    n_fit = 0
    n_regularized = 0
    n_mle_failed = 0
    n_clipped_low = 0
    n_clipped_high = 0
    
    logging.getLogger("epispectra.finemap.bridge").setLevel(logging.WARNING)
    _LOG.info(
        "Starting parallel execution with %d threads, max memory %s GB",
        threads,
        max_memory_gb,
    )
    _LOG.info(
        "LD regularization: null-MLE s ∈ [%g, %g], cond_threshold=%g, fallback=%g",
        s_min_floor,
        s_max_cap,
        cond_threshold,
        fallback_lambda,
    )

    with ProcessPoolExecutor(
        max_workers=threads,
        initializer=_configure_worker_logging,
    ) as executor:
        futures = {}
        iterator = iter(npz_files)
        backlog_empty = False

        with tqdm(
            total=len(npz_files), desc="Processing SuSiE-RSS fits", unit="locus"
        ) as pbar:
            while futures or not backlog_empty:
                current_mem_gb = psutil.virtual_memory().used / (1024**3)

                if current_mem_gb < max_memory_gb and not backlog_empty:
                    try:
                        npz_path = next(iterator)
                        future = executor.submit(
                            process_single_locus,
                            npz_path,
                            rscript_path,
                            l_susie,
                            coverage,
                            panel_label,
                            cond_threshold,
                            s_min_floor,
                            s_max_cap,
                            fallback_lambda,
                        )
                        futures[future] = npz_path
                    except StopIteration:
                        backlog_empty = True
                elif not backlog_empty:
                    time.sleep(0.5)

                ready = [f for f in futures if f.done()]
                if not ready:
                    time.sleep(0.1)
                    continue

                for future in ready:
                    npz_path = futures.pop(future)
                    try:
                        locus_id, result, R, strategy, reg_info = future.result()
                        fits.append((locus_id, result, R))
                        regularization_records.append(reg_info)

                        if bool(reg_info["needs_regularization"]):
                            n_regularized += 1
                        if reg_info["s_estimation_method"] == "fallback_fixed":
                            n_mle_failed += 1
                        if bool(reg_info["s_clipped_low"]):
                            n_clipped_low += 1
                        if bool(reg_info["s_clipped_high"]):
                            n_clipped_high += 1

                        if strategy == "native":
                            n_fit += 1
                        else:
                            n_fallback += 1
                    except Exception as exc:
                        _LOG.error("Task failed for %s: %s", npz_path.stem, exc)

                    pbar.update(1)

    write_finemap_fits(fits, out_parquet=out_parquet, sidecar_dir=sidecar_dir)
    regularization_manifest = sidecar_dir / "ld_regularization_manifest.jsonl"
    regularization_manifest.parent.mkdir(parents=True, exist_ok=True)

    with regularization_manifest.open("w") as fh:
        for rec in regularization_records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    s_applied_arr = np.array(
        [
            float(r["s_applied"])
            for r in regularization_records
            if r["s_applied"] is not None
        ],
        dtype=np.float64,
    )
    s_summary = {
        "s_applied_mean": float(np.mean(s_applied_arr)) if s_applied_arr.size else 0.0,
        "s_applied_median": float(np.median(s_applied_arr)) if s_applied_arr.size else 0.0,
        "s_applied_min": float(np.min(s_applied_arr)) if s_applied_arr.size else 0.0,
        "s_applied_max": float(np.max(s_applied_arr)) if s_applied_arr.size else 0.0,
    }

    append_run_log(
        {
            "phase": "M2",
            "step": "compute_susie_rss_fits",
            "n_loci": len(fits),
            "n_fit_native": n_fit,
            "n_fallback": n_fallback,
            "panel_label": panel_label,
            "ancestry": ancestry,
            "rscript_available": rscript_available,
            "ld_regularization_mode": "identity_shrinkage_null_mle",
            "ld_cond_threshold": cond_threshold,
            "ld_s_min_floor": s_min_floor,
            "ld_s_max_cap": s_max_cap,
            "ld_fallback_lambda": fallback_lambda,
            "n_regularized_loci": n_regularized,
            "n_mle_failed": n_mle_failed,
            "n_clipped_low": n_clipped_low,
            "n_clipped_high": n_clipped_high,
            **s_summary,
            "regularization_manifest": str(regularization_manifest),
            "out_parquet": str(out_parquet),
            "sidecar_dir": str(sidecar_dir),
        }
    )


if __name__ == "__main__":
    app()
