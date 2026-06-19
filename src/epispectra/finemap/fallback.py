"""Fallback / re-entry path for SuSiE-RSS convergence failures (v0.3.1).

In v0.2 this module wrapped the SuSiE-RSS path as a *fallback* for fSuSiE.
v0.3.1 promotes SuSiE-RSS to the *main* fine-mapping path (fSuSiE is removed
per `docs/v3_00 §3 + §7.2`). This module is preserved as a thin wrapper that
explicitly tags the result with `fallback_used = "susie_rss_direct"` so the
P2 audit trail records when a caller bypassed the standard producer pipeline
and invoked SuSiE-RSS directly (e.g. for one-off re-runs).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import numpy.typing as npt

from epispectra.finemap.bridge import SusieRssBridge
from epispectra.finemap.schema import FineMapResult
from epispectra.util.logging import get_logger

_LOG = get_logger(__name__)

FloatArray = npt.NDArray[np.float64]


def susie_rss_fallback(
    variant_ids: list[str],
    z_scores: FloatArray,
    ld_matrix: FloatArray,
    n_ref: int,
    L_SuSiE: int = 10,
    coverage: float = 0.95,
    ld_panel: str = "unknown",
    kappa: float = 1e-3,
    r_script_path: Path = Path("scripts/finemap/fit_susie_rss.R"),
) -> FineMapResult:
    """Direct SuSiE-RSS call, tagged as an explicit re-entry (not the main path).

    Defaults `kappa = 1e-3` rather than `0.0` because direct re-entry is most
    often invoked precisely when the LD matrix is poorly conditioned (the P2
    audit flagged a failure).
    """
    _LOG.info(
        "Invoking SuSiE-RSS direct re-entry (P=%d, L_SuSiE=%d, coverage=%g, κ=%g)",
        len(variant_ids),
        L_SuSiE,
        coverage,
        kappa,
    )
    bridge = SusieRssBridge(r_script_path=r_script_path)
    result = bridge.fit(
        variant_ids=variant_ids,
        z_scores=z_scores,
        ld_matrix=ld_matrix,
        n_ref=n_ref,
        L_SuSiE=L_SuSiE,
        coverage=coverage,
        ld_panel=ld_panel,
        kappa=kappa,
    )
    if result.fallback_used is None:
        result = result.model_copy(update={"fallback_used": "susie_rss_direct"})
    return result
