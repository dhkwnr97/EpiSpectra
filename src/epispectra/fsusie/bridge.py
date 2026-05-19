"""fSuSiE bridge via R subprocess.

Why subprocess and not rpy2? Two reasons:

1. **Cross-platform install**: `rpy2` is notoriously hard to set up on
   Windows (needs matching MSVC build of R). The subprocess approach only
   requires `Rscript` on PATH, which any standard R 4.4 install provides.
2. **Decoupling**: the JSON-in / JSON-out contract makes the R side
   debuggable in isolation. Re-running `Rscript fit_fsusie.R --input ...`
   reproduces the call.

The R script lives in `scripts/fsusie/fit_fsusie.R`. We invoke it with:

    Rscript scripts/fsusie/fit_fsusie.R \\
        --input <tmp_input.json> \\
        --output <tmp_output.json>

Input JSON schema:

    {
      "variant_ids": [str, ...],
      "z_scores":     [float, ...],         # per-variant standardized z
      "ld_matrix":    [[float, ...], ...],  # symmetric P×P correlation matrix
      "n_ref":        int,
      "L_SuSiE":      int,
      "alpha_fsusie": float,
      "kappa":        float
    }

Output JSON schema matches `FSusieResult` field-for-field.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import polars as pl

from epispectra.fsusie.schema import FSusieResult
from epispectra.util.logging import get_logger

_LOG = get_logger(__name__)


def _rscript_executable() -> str:
    """Return the path to `Rscript`, or raise a helpful error if absent."""
    for candidate in ("Rscript", "Rscript.exe"):
        path = shutil.which(candidate)
        if path is not None:
            return path
    raise FileNotFoundError(
        "Rscript not found on PATH. Install R 4.4 from https://www.r-project.org/ "
        "and ensure susieR ≥ 0.12.35 is installed (run `install.packages('susieR')` "
        "in an R console)."
    )


def _check_ld_matrix(R: np.ndarray, *, max_cond: float = 1e6, kappa: float) -> tuple[np.ndarray, float]:
    """P2 mitigation: check `cond(R)`; regularize if ill-conditioned.

    Returns (possibly-regularized R, kappa_used).
    """
    if R.ndim != 2 or R.shape[0] != R.shape[1]:
        raise ValueError(f"LD matrix must be square 2-D, got shape {R.shape}")
    p = R.shape[0]
    if p == 0:
        return R, 0.0
    # Use eigvalsh for the symmetric case; condition = lam_max / max(lam_min, eps)
    eig = np.linalg.eigvalsh(R)
    lam_max = float(np.max(eig))
    lam_min = float(np.min(eig))
    cond = lam_max / max(lam_min, np.finfo(np.float64).eps)
    if cond > max_cond:
        kappa_used = kappa if kappa > 0 else 1e-3
        _LOG.warning(
            "LD matrix condition number %.3g exceeds %.0g; applying R ← R + %g·I (P2)",
            cond, max_cond, kappa_used,
        )
        return R + kappa_used * np.eye(p), kappa_used
    return R, kappa


class FSusieBridge:
    """Subprocess-based fSuSiE caller.

    Parameters
    ----------
    r_script_path:
        Path to `scripts/fsusie/fit_fsusie.R`. Default looks in the project's
        canonical location.
    timeout_s:
        Subprocess timeout in seconds (default 600 — fSuSiE on a 1000-SNP locus
        with `L_SuSiE=10` converges in tens of seconds typically).
    rscript:
        Override the `Rscript` binary path; default = first `Rscript` on PATH.
    """

    def __init__(
        self,
        r_script_path: Path = Path("scripts/fsusie/fit_fsusie.R"),
        timeout_s: float = 600.0,
        rscript: str | None = None,
    ) -> None:
        if not r_script_path.exists():
            raise FileNotFoundError(
                f"fSuSiE R script not found at {r_script_path}. "
                "M2 ships scripts/fsusie/fit_fsusie.R; copy or extend it."
            )
        self.r_script_path: Path = r_script_path
        self.timeout_s: float = timeout_s
        self._rscript: str = rscript if rscript is not None else _rscript_executable()

    def fit(
        self,
        variant_ids: list[str],
        z_scores: np.ndarray,
        ld_matrix: np.ndarray,
        n_ref: int,
        L_SuSiE: int = 10,
        alpha_fsusie: float = 0.95,
        ld_panel: str = "unknown",
        kappa: float = 0.0,
    ) -> FSusieResult:
        """Fit fSuSiE via susie_rss, called through Rscript.

        Parameters
        ----------
        variant_ids:
            Length-P list of canonical IDs.
        z_scores:
            Length-P numpy array of z-scores (GWAS-style summary statistics).
        ld_matrix:
            P×P symmetric correlation matrix (LD).
        n_ref:
            LD reference panel sample size (recorded for P2 audit).
        L_SuSiE:
            Number of single-effect components. Default 10.
        alpha_fsusie:
            Credible-set coverage. Default 0.95.
        ld_panel:
            LD panel identifier (e.g. "UKB_EUR") for the audit trail.
        kappa:
            User-supplied regularization. If `cond(R) > 1e6`, we auto-apply
            `1e-3` if `kappa` is `0`; otherwise honor the caller's value.

        Returns
        -------
        FSusieResult
        """
        if z_scores.shape[0] != ld_matrix.shape[0] or z_scores.shape[0] != len(variant_ids):
            raise ValueError(
                f"shape mismatch: z={z_scores.shape}, R={ld_matrix.shape}, "
                f"variant_ids={len(variant_ids)}"
            )
        if alpha_fsusie <= 0.0 or alpha_fsusie >= 1.0:
            raise ValueError(f"alpha_fsusie must be in (0, 1), got {alpha_fsusie}")

        R_checked, kappa_used = _check_ld_matrix(ld_matrix, kappa=kappa)

        # Marshal to JSON
        payload = {
            "variant_ids": variant_ids,
            "z_scores": z_scores.astype(np.float64).tolist(),
            "ld_matrix": R_checked.astype(np.float64).tolist(),
            "n_ref": int(n_ref),
            "L_SuSiE": int(L_SuSiE),
            "alpha_fsusie": float(alpha_fsusie),
            "kappa": float(kappa_used),
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            in_path = tmp / "input.json"
            out_path = tmp / "output.json"
            in_path.write_text(json.dumps(payload), encoding="utf-8")

            cmd = [
                self._rscript,
                "--vanilla",
                str(self.r_script_path),
                "--input", str(in_path),
                "--output", str(out_path),
            ]
            _LOG.info("Invoking fSuSiE via Rscript (P=%d, L_SuSiE=%d, α=%g)",
                      len(variant_ids), L_SuSiE, alpha_fsusie)
            try:
                proc = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    timeout=self.timeout_s,
                    check=False,
                )
            except subprocess.TimeoutExpired as exc:
                raise RuntimeError(
                    f"fSuSiE subprocess timed out after {self.timeout_s} s"
                ) from exc

            if proc.returncode != 0:
                raise RuntimeError(
                    f"fSuSiE Rscript exited with code {proc.returncode}\n"
                    f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
                )

            if not out_path.exists():
                raise RuntimeError(
                    f"fSuSiE Rscript completed but did not write {out_path}\n"
                    f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
                )
            raw = json.loads(out_path.read_text(encoding="utf-8"))

        return FSusieResult(
            variant_ids=raw["variant_ids"],
            pip=raw["pip"],
            cs_id=raw["cs_id"],
            cs_size=int(raw.get("cs_size", 0)),
            theta_hat=raw.get("theta_hat", [0.0] * 5),
            alpha_fsusie=float(raw.get("alpha_fsusie", alpha_fsusie)),
            L_SuSiE=int(raw.get("L_SuSiE", L_SuSiE)),
            ld_panel=raw.get("ld_panel", ld_panel),
            n_ref=int(raw.get("n_ref", n_ref)),
            kappa=float(raw.get("kappa", kappa_used)),
            fallback_used=raw.get("fallback_used"),
        )


def fsusie_result_to_dataframe(result: FSusieResult) -> pl.DataFrame:
    """Convenience: convert an `FSusieResult` to a per-variant Polars DataFrame
    suitable for merging into the feature table.

    Output columns:
    `variant_id`, `pip`, `cs_id`, `cs_size`, `theta_hat_1` … `theta_hat_5`,
    `ld_panel`, `n_ref`, `kappa`, `fallback_used`.
    """
    n = len(result.variant_ids)
    cols: dict[str, list[object]] = {
        "variant_id": list(result.variant_ids),
        "pip": list(result.pip),
        "cs_id": list(result.cs_id),
        "cs_size": [result.cs_size] * n,
        "ld_panel": [result.ld_panel] * n,
        "n_ref": [result.n_ref] * n,
        "kappa": [result.kappa] * n,
        "fallback_used": [result.fallback_used] * n,
    }
    # Pad theta_hat to exactly 5 scales
    theta = list(result.theta_hat) + [0.0] * max(0, 5 - len(result.theta_hat))
    for i in range(5):
        cols[f"theta_hat_{i+1}"] = [float(theta[i])] * n
    return pl.DataFrame(cols)
