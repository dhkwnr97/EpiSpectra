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
from collections.abc import Sequence
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Any, cast

import numpy as np
import numpy.typing as npt
import polars as pl
from numpy.typing import NDArray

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


# The bridge of the v2 path ``finemap.method: susie_rss``. The classes above are v1 code.

_R_SCRIPT = "fit_susie_rss.R"
_NEEDS = (
    "the susie_rss path needs R and its packages susieR and jsonlite "
    '(in R: install.packages(c("susieR", "jsonlite")))'
)
_ERROR_TAIL = 2000  # characters of R's error output that an error shows
_WRITE_ROWS = 1024  # rows of the LD matrix that are converted and written at a time


class SusieError(RuntimeError):
    """R or susieR is missing, or the fit failed."""


@dataclass(frozen=True)
class SusieFit:
    """What ``susieR::susie_rss`` returns of one locus; L effects over m variants."""

    lbf: NDArray[np.float64]  # (L, m), ``lbf_variable``
    alpha: NDArray[np.float64]  # (L, m), as susieR gives it
    prior_var: NDArray[np.float64]  # (L,), ``V``
    converged: bool
    ld_z_lambda: float | None  # of ``estimate_s_rss``; None if not asked for
    version: str | None = None  # of susieR


def _r_command() -> list[str]:
    """``Rscript --vanilla`` and the script of this package."""
    rscript = shutil.which("Rscript")
    if rscript is None:
        raise SusieError(f"Rscript is not on the PATH: install R; {_NEEDS}")
    # The package is installed as files, so this is the path of the script itself.
    script = resources.files("epispectra.susie") / _R_SCRIPT
    return [rscript, "--vanilla", str(script)]


def susie_rss(
    z: NDArray[Any],
    r: NDArray[Any],
    n: int,
    prior_weights: NDArray[Any],
    n_effects: int = 10,
    *,
    mismatch: bool = False,
    command: Sequence[str] | None = None,
    timeout_s: float = 3600.0,
) -> SusieFit:
    """Run ``susieR::susie_rss(z, R, n, L, prior_weights)``; every other argument is default.

    ``r`` is the m by m correlation matrix of the variants of ``z``; ``L`` is
    ``n_effects``, but no more than m. With ``mismatch`` the script also computes
    ``estimate_s_rss``, without which ``ld_z_lambda`` is None. ``command`` is what is run, ``Rscript`` with the
    script of this package by default; it gets one further argument, a directory that holds
    ``input.json`` and the matrix ``r.bin`` and in which it writes ``output.json``,
    ``alpha.bin`` and ``lbf.bin``. Matrices are raw little-endian float64, row by row.

    ``SusieError`` if R or a package is missing, if the program fails or if it takes longer
    than ``timeout_s`` seconds.
    """
    m = z.size
    if r.shape != (m, m) or prior_weights.shape != (m,):
        raise ValueError(
            f"z ({m}), r {r.shape} and prior_weights {prior_weights.shape} do not agree"
        )
    effects = min(n_effects, m)
    argv = list(command) if command is not None else _r_command()
    with tempfile.TemporaryDirectory(prefix="epispectra-susie-") as directory:
        work = Path(directory)
        request = {
            "z": z.tolist(),
            "prior_weights": prior_weights.tolist(),
            "n": int(n),
            "L": effects,
            "m": m,
            "mismatch": mismatch,
        }
        (work / "input.json").write_text(json.dumps(request, allow_nan=False), encoding="utf-8")
        with (work / "r.bin").open("wb") as handle:
            for start in range(0, m, _WRITE_ROWS):
                handle.write(r[start : start + _WRITE_ROWS].astype("<f8").tobytes())
        try:
            done = subprocess.run(
                [*argv, str(work)],
                capture_output=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired as error:
            raise SusieError(f"susie_rss did not finish within {timeout_s} s") from error
        except OSError as error:
            raise SusieError(f"cannot run {argv[0]}: {error}; {_NEEDS}") from error
        tail = done.stderr[-_ERROR_TAIL:].strip()
        if done.returncode != 0:
            raise SusieError(f"susie_rss failed with exit code {done.returncode}:\n{tail}")
        try:
            output = json.loads((work / "output.json").read_text(encoding="utf-8"))
            alpha, lbf = (
                np.fromfile(work / name, dtype="<f8").astype(np.float64).reshape(effects, m)
                for name in ("alpha.bin", "lbf.bin")
            )
            prior_var = np.asarray(output["V"], dtype=np.float64).reshape(effects)
            z_lambda = output["ld_z_lambda"]
            return SusieFit(
                lbf=lbf,
                alpha=alpha,
                prior_var=prior_var,
                converged=bool(output["converged"]),
                ld_z_lambda=None if z_lambda is None else float(cast(float, z_lambda)),
                version=str(output["version"]),
            )
        except (OSError, ValueError, KeyError, TypeError) as error:
            raise SusieError(f"susie_rss gave no result that can be read: {error}\n{tail}") from error
