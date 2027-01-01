r"""SuSiE-RSS bridge via R subprocess (was `epispectra.fsusie.bridge`).

Why subprocess and not rpy2? Two reasons:

1. **Cross-platform install**: `rpy2` is notoriously hard to set up on
   Windows (needs matching MSVC build of R). The subprocess approach only
   requires `Rscript` on PATH, which any standard R 4.4 install provides.
2. **Decoupling**: the JSON-in / JSON-out contract makes the R side
   debuggable in isolation. Re-running `Rscript fit_susie_rss.R --input ...`
   reproduces the call.

The R script lives in `scripts/finemap/fit_susie_rss.R`. We invoke it with:

    Rscript --vanilla scripts/finemap/fit_susie_rss.R \
        --input <tmp_input.json> \
        --output <tmp_output.json>

Input JSON schema:

    {
      "variant_ids": [str, ...],
      "z_scores":    [float, ...],         # per-variant standardized z
      "ld_matrix":   [[float, ...], ...],  # symmetric PxP correlation matrix
      "n_ref":       int,
      "L_SuSiE":     int,
      "coverage":    float,                # was alpha_fsusie
      "kappa":       float
    }

Output JSON schema matches `FineMapResult` field-for-field, including the
`posterior_beta` vector that GPW (L1b) consumes downstream.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import numpy.typing as npt
import polars as pl

from epispectra.susie.schema import FineMapResult
from epispectra.util.logging import get_logger

_LOG = get_logger(__name__)

FloatArray = npt.NDArray[np.float64]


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


def _check_ld_matrix(
    R: FloatArray, *, max_cond: float = 1e6, kappa: float
) -> tuple[FloatArray, float]:
    """P2 mitigation: check `cond(R)`; regularize if ill-conditioned.

    Returns (possibly-regularized R, kappa_used).
    """
    if R.ndim != 2 or R.shape[0] != R.shape[1]:
        raise ValueError(f"LD matrix must be square 2-D, got shape {R.shape}")
    p = R.shape[0]
    if p == 0:
        return R, 0.0
    eig = np.linalg.eigvalsh(R)
    lam_max = float(np.max(eig))
    lam_min = float(np.min(eig))
    cond = lam_max / max(lam_min, np.finfo(np.float64).eps)
    if cond > max_cond:
        kappa_used = kappa if kappa > 0 else 1e-3
        _LOG.warning(
            "LD matrix condition number %.3g exceeds %.0g; applying R ← R + %g·I (P2)",
            cond,
            max_cond,
            kappa_used,
        )
        R_reg = R + kappa_used * np.eye(p)

        # Rescale back to a correlation matrix: diag(R) = 1.
        d = np.sqrt(np.diag(R_reg))
        R_reg = R_reg / np.outer(d, d)
        R_reg = (R_reg + R_reg.T) / 2.0
        np.fill_diagonal(R_reg, 1.0)

        return R_reg, kappa_used
    return R, kappa


class SusieRssBridge:
    """Subprocess-based SuSiE-RSS caller (was `FSusieBridge`).

    Parameters
    ----------
    r_script_path:
        Path to `scripts/finemap/fit_susie_rss.R`. Default looks in the project's
        canonical location.
    timeout_s:
        Subprocess timeout in seconds (default 600 — susie_rss on a 1000-SNP locus
        with `L_SuSiE=10` converges in seconds to tens of seconds typically).
    rscript:
        Override the `Rscript` binary path; default = first `Rscript` on PATH.
    """

    def __init__(
        self,
        r_script_path: Path = Path("scripts/finemap/fit_susie_rss.R"),
        timeout_s: float = 600.0,
        rscript: str | None = None,
    ) -> None:
        if not r_script_path.exists():
            raise FileNotFoundError(
                f"SuSiE-RSS R script not found at {r_script_path}. "
                "v0.3.1 ships scripts/finemap/fit_susie_rss.R; copy or extend it."
            )
        self.r_script_path: Path = r_script_path
        self.timeout_s: float = timeout_s
        self._rscript: str = rscript if rscript is not None else _rscript_executable()

    def fit(
        self,
        variant_ids: list[str],
        z_scores: FloatArray,
        ld_matrix: FloatArray,
        n_ref: int,
        L_SuSiE: int = 10,
        coverage: float = 0.95,
        ld_panel: str = "unknown",
        kappa: float = 0.0,
    ) -> FineMapResult:
        """Fit SuSiE-RSS via Rscript.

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
        coverage:
            Credible-set coverage α. Default 0.95.
        ld_panel:
            LD panel identifier (e.g. "UKB_EUR") for the audit trail.
        kappa:
            User-supplied regularization. If `cond(R) > 1e6`, we auto-apply
            `1e-3` if `kappa` is `0`; otherwise honor the caller's value.

        Returns
        -------
        FineMapResult
        """
        if z_scores.shape[0] != ld_matrix.shape[0] or z_scores.shape[0] != len(variant_ids):
            raise ValueError(
                f"shape mismatch: z={z_scores.shape}, R={ld_matrix.shape}, "
                f"variant_ids={len(variant_ids)}"
            )
        if coverage <= 0.0 or coverage >= 1.0:
            raise ValueError(f"coverage must be in (0, 1), got {coverage}")

        R_checked, kappa_used = _check_ld_matrix(ld_matrix, kappa=kappa)

        payload = {
            "variant_ids": variant_ids,
            "z_scores": z_scores.astype(np.float64).tolist(),
            "ld_matrix": R_checked.astype(np.float64).tolist(),
            "n_ref": int(n_ref),
            "L_SuSiE": int(L_SuSiE),
            "coverage": float(coverage),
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
                "--input",
                str(in_path),
                "--output",
                str(out_path),
            ]
            _LOG.info(
                "Invoking SuSiE-RSS via Rscript (P=%d, L_SuSiE=%d, coverage=%g)",
                len(variant_ids),
                L_SuSiE,
                coverage,
            )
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
                    f"SuSiE-RSS subprocess timed out after {self.timeout_s} s"
                ) from exc

            if proc.returncode != 0:
                raise RuntimeError(
                    f"SuSiE-RSS Rscript exited with code {proc.returncode}\n"
                    f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
                )

            if not out_path.exists():
                raise RuntimeError(
                    f"SuSiE-RSS Rscript completed but did not write {out_path}\n"
                    f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
                )
            raw = json.loads(out_path.read_text(encoding="utf-8"))

        raw_variant_ids = list(raw["variant_ids"])

        raw_cs_size = raw.get("cs_size", [0] * len(raw_variant_ids))
        if raw_cs_size is None:
            raw_cs_size = [0] * len(raw_variant_ids)
        elif isinstance(raw_cs_size, (int, float)):
            raw_cs_size = [int(raw_cs_size)] * len(raw_variant_ids)

        raw_cs_id = raw.get("cs_id", [-1] * len(raw_variant_ids))
        inferred_n_credible_sets = len({int(x) for x in raw_cs_id if int(x) >= 0})

        posterior_beta = raw.get("posterior_beta")
        if posterior_beta is None:
            posterior_beta = [0.0] * len(raw_variant_ids)

        return FineMapResult(
            variant_ids=raw_variant_ids,
            pip=[float(x) for x in raw["pip"]],
            posterior_beta=[float(x) for x in posterior_beta],
            cs_id=[int(x) for x in raw_cs_id],
            cs_size=[int(x) for x in raw_cs_size],
            n_credible_sets=int(raw.get("n_credible_sets", inferred_n_credible_sets)),
            coverage=float(raw.get("coverage", coverage)),
            L_SuSiE=int(raw.get("L_SuSiE", L_SuSiE)),
            ld_panel=raw.get("ld_panel", ld_panel),
            n_ref=int(raw.get("n_ref", n_ref)),
            kappa=float(raw.get("kappa", kappa_used)),
            fallback_used=raw.get("fallback_used"),
        )


def finemap_result_to_dataframe(result: FineMapResult) -> pl.DataFrame:
    """Convenience: convert a `FineMapResult` to a per-variant Polars DataFrame.

    Output columns: `variant_id`, `pip`, `posterior_beta`, `cs_id`, `cs_size`,
    `n_credible_sets`, `ld_panel`, `n_ref`, `kappa`, `fallback_used`.
    """
    n = len(result.variant_ids)
    cs_sizes: list[object] = list(result.cs_size)
    if len(cs_sizes) != n:
        raise ValueError(f"cs_size length mismatch: cs_size={len(cs_sizes)}, variants={n}")

    cols: dict[str, list[object]] = {
        "variant_id": list(result.variant_ids),
        "pip": list(result.pip),
        "posterior_beta": list(result.posterior_beta),
        "cs_id": list(result.cs_id),
        "cs_size": cs_sizes,
        "n_credible_sets": [result.n_credible_sets] * n,
        "ld_panel": [result.ld_panel] * n,
        "n_ref": [result.n_ref] * n,
        "kappa": [result.kappa] * n,
        "fallback_used": [result.fallback_used] * n,
    }
    return pl.DataFrame(cols)
