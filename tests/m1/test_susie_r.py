# ruff: noqa: E702
"""Tests that run susieR. They are skipped without R, susieR and jsonlite, and CI leaves
out the marker ``susie``. Run them on Linux or WSL2 with R:

    uv run --extra dev --extra susie pytest -m susie tests/m1/test_susie_r.py -q
"""

import shutil
import subprocess

import numpy as np
import pytest

from epispectra.m1.susie_path import (
    ALPHA_TOLERANCE,
    AlignedLocus,
    effect_ledger,
    fit_locus,
    pip_from_alpha,
)
from epispectra.susie.bridge import susie_rss
from tests.fixtures.susie_standin import (
    formula_gap,
    standin_susie_rss,
    two_signal_locus,
    uneven_prior_locus,
)


def _has_susier() -> bool:
    rscript = shutil.which("Rscript")
    if rscript is None:
        return False
    check = 'quit(status = !all(sapply(c("susieR", "jsonlite"), requireNamespace, quietly = TRUE)))'
    done = subprocess.run([rscript, "--vanilla", "-e", check], capture_output=True, check=False)
    return done.returncode == 0


@pytest.fixture(autouse=True)
def _needs_susier() -> None:  # pyright: ignore[reportUnusedFunction]
    # In a fixture, so that a run that deselects the marker starts no R.
    if not _has_susier():
        pytest.skip("needs Rscript with the packages susieR and jsonlite")


@pytest.mark.susie
def test_two_signals_with_real_susier():
    x, z, causal = two_signal_locus(n=5000, m=200, seed=0)               # two causal variants in low LD
    fit = susie_rss(z, np.corrcoef(x.T), 5000, np.full(200, 1 / 200))
    la, _ = effect_ledger(fit.lbf, np.zeros(200)); keep = fit.prior_var > 1e-9
    assert np.abs(np.exp(la) - fit.alpha).max() <= 1e-6 and (pip_from_alpha(np.exp(la), keep)[causal] > 0.9).all()


@pytest.mark.susie
def test_uneven_prior_weights_give_the_alpha_of_the_installed_version():
    """``fit_locus`` raises if the formula for the version of susieR is wrong.

    At the causal variants and their copies the prior weights are near the constant which
    later releases add to them, so that the two formulas give different alphas.
    """
    x, z, causal, score = uneven_prior_locus()
    locus = AlignedLocus(
        rows=np.arange(200), z=z, r=np.corrcoef(x.T).astype(np.float32), n=5000,
        n_no_ld=0, n_no_direction=0,
    )
    # Needs no R: with the Bayes factors of the stand-in the formulas are far apart.
    lbf = standin_susie_rss(z, locus.r, locus.n, np.full(200, 1 / 200)).lbf
    assert formula_gap(lbf, score) > 100 * ALPHA_TOLERANCE
    fitted = fit_locus(locus, score, "two_signals", mismatch=True)
    assert fitted.keep.sum() >= 2 and fitted.ld_z_lambda is not None and fitted.ld_z_lambda < 0.05
    assert (pip_from_alpha(np.exp(fitted.log_alpha), fitted.keep)[causal] > 0.5).all()
