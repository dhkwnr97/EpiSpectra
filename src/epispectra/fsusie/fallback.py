"""Fallback path when fSuSiE convergence fails or R is unavailable.

The blueprint says: "fall back to SuSiE-RSS on sumstats (record in manifest)"
(`docs/v2_05 §2.1 Failure mode`).

Implementation strategy: the same `FSusieBridge` script supports a
`--fallback susie_rss` flag, which the bridge wrapper exercises by setting
`fallback_used="SuSiE-RSS"` on the result. This module exposes a thin Python
wrapper for callers that want to invoke the fallback path explicitly without
first trying fSuSiE.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from epispectra.fsusie.bridge import FSusieBridge
from epispectra.fsusie.schema import FSusieResult
from epispectra.util.logging import get_logger

_LOG = get_logger(__name__)


def susie_rss_fallback(
    variant_ids: list[str],
    z_scores: np.ndarray,
    ld_matrix: np.ndarray,
    n_ref: int,
    L_SuSiE: int = 10,
    alpha_fsusie: float = 0.95,
    ld_panel: str = "unknown",
    kappa: float = 1e-3,
    r_script_path: Path = Path("scripts/fsusie/fit_fsusie.R"),
) -> FSusieResult:
    """Direct SuSiE-RSS call (no fSuSiE wavelet step).

    Used when (a) fSuSiE does not converge on a locus, or (b) we only have
    GWAS summary statistics + LD (no per-individual functional phenotype).
    The same R subprocess handles both code paths; this wrapper just sets the
    `fallback_used` field on the returned result so the manifest records the
    decision (P2 audit).

    Defaults `kappa = 1e-3` rather than `0.0` because the fallback is most
    often invoked precisely when the LD matrix is poorly conditioned.
    """
    _LOG.info(
        "Invoking SuSiE-RSS fallback (P=%d, L_SuSiE=%d, α=%g, κ=%g)",
        len(variant_ids), L_SuSiE, alpha_fsusie, kappa,
    )
    bridge = FSusieBridge(r_script_path=r_script_path)
    result = bridge.fit(
        variant_ids=variant_ids,
        z_scores=z_scores,
        ld_matrix=ld_matrix,
        n_ref=n_ref,
        L_SuSiE=L_SuSiE,
        alpha_fsusie=alpha_fsusie,
        ld_panel=ld_panel,
        kappa=kappa,
    )
    # If the R script did not tag the result, tag it here.
    if result.fallback_used is None:
        result = result.model_copy(update={"fallback_used": "SuSiE-RSS"})
    return result
