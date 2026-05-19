"""P1-P5 sanity-check suite — orchestration + individual checks."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from epispectra.features.standardize import PerModalityStandardizer
from epispectra.stats.sanity import (
    SanityReport,
    p1_locus_leak_check,
    p2_ld_panel_check,
    p4_no_p_as_significance,
    p5_standardization_check,
    run_all_sanity,
)

# ----- P1: locus leak -----

def test_p1_no_overlap_passes() -> None:
    """chr8+chr22 holdout / chr1-7,9-21 train: no shared chromosomes → PASS."""
    train = pl.DataFrame({"chromosome": ["chr1", "chr1", "chr2"], "position": [100, 200, 100]})
    test = pl.DataFrame({"chromosome": ["chr8", "chr8", "chr22"], "position": [100, 200, 100]})
    out = p1_locus_leak_check(train, test)
    assert out.status == "PASS"


def test_p1_close_pair_fails() -> None:
    """test variant within 100kb of train variant → leak."""
    train = pl.DataFrame({"chromosome": ["chr1"], "position": [1_000_000]})
    test = pl.DataFrame({"chromosome": ["chr1"], "position": [1_050_000]})
    out = p1_locus_leak_check(train, test, min_kb=500)
    assert out.status == "FAIL"
    assert out.details["min_distance_kb"] == pytest.approx(50.0)


def test_p1_far_pair_passes() -> None:
    train = pl.DataFrame({"chromosome": ["chr1"], "position": [1_000_000]})
    test = pl.DataFrame({"chromosome": ["chr1"], "position": [10_000_000]})
    out = p1_locus_leak_check(train, test, min_kb=500)
    assert out.status == "PASS"
    assert out.details["min_distance_kb"] >= 500


# ----- P2: LD panel -----

@pytest.mark.math
def test_p2_well_conditioned_R_passes() -> None:
    """Identity-like correlation matrix → cond ≈ 1."""
    R = np.eye(10) + 0.1 * np.ones((10, 10))
    out = p2_ld_panel_check(R=R, n_ref=10000, panel_label="UKB_EUR", ancestry_match=True)
    assert out.status == "PASS"


@pytest.mark.math
def test_p2_ill_conditioned_R_fails() -> None:
    """Singular-ish R (one eigenvalue near zero) → cond → ∞ → FAIL."""
    rng = np.random.default_rng(0)
    A = rng.standard_normal((20, 20))
    R = A.T @ A
    # Make near-singular by zeroing the smallest eigenvalue
    eig, vec = np.linalg.eigh(R)
    eig[0] = 1e-12
    R = vec @ np.diag(eig) @ vec.T
    # Symmetrize
    R = (R + R.T) / 2

    out = p2_ld_panel_check(R=R, n_ref=10000, panel_label="custom", ancestry_match=True)
    assert out.status == "FAIL"
    assert out.details["cond"] > 1e6


def test_p2_ancestry_mismatch_fails() -> None:
    R = np.eye(5)
    out = p2_ld_panel_check(R=R, n_ref=1000, panel_label="AFR", ancestry_match=False)
    assert out.status == "FAIL"


def test_p2_no_ld_returns_na() -> None:
    out = p2_ld_panel_check(R=None, n_ref=None, panel_label="none", ancestry_match=False)
    assert out.status == "N/A"


# ----- P4: SHAP-as-significance -----

def test_p4_no_manuscript_returns_na(tmp_path) -> None:
    out = p4_no_p_as_significance(tmp_path / "absent.tex")
    assert out.status == "N/A"


def test_p4_clean_manuscript_passes(tmp_path) -> None:
    p = tmp_path / "manuscript.tex"
    p.write_text(
        "We compute SHAP attributions to interpret feature contributions; "
        "these are not significance tests, per P4 of the project rules.",
        encoding="utf-8",
    )
    out = p4_no_p_as_significance(p)
    assert out.status == "PASS"


def test_p4_flags_antipatterns(tmp_path) -> None:
    p = tmp_path / "manuscript.tex"
    p.write_text(
        "We find high SHAP values significant for the wavelet group.",
        encoding="utf-8",
    )
    out = p4_no_p_as_significance(p)
    assert out.status == "FAIL"
    assert len(out.details["flags"]) >= 1


# ----- P5: standardization -----

def test_p5_unfit_standardizer_fails() -> None:
    out = p5_standardization_check(PerModalityStandardizer())
    assert out.status == "FAIL"


def test_p5_correct_fold_passes() -> None:
    s = PerModalityStandardizer()
    df = pl.DataFrame({"ag_rna__bin_0": np.random.default_rng(0).standard_normal(100)})
    s.fit(df, fold_id=3)
    out = p5_standardization_check(s, fit_fold_id_expected=3)
    assert out.status == "PASS"


def test_p5_wrong_fold_fails() -> None:
    s = PerModalityStandardizer()
    df = pl.DataFrame({"ag_rna__bin_0": np.random.default_rng(0).standard_normal(100)})
    s.fit(df, fold_id=3)
    out = p5_standardization_check(s, fit_fold_id_expected=2)
    assert out.status == "FAIL"
    assert out.details["got"] == 3


def test_p5_no_standardizer_returns_na() -> None:
    out = p5_standardization_check(None)
    assert out.status == "N/A"


# ----- Orchestration -----

def test_run_all_sanity_yields_report() -> None:
    train = pl.DataFrame({"chromosome": ["chr1"], "position": [1_000_000]})
    test = pl.DataFrame({"chromosome": ["chr8"], "position": [5_000_000]})
    report = run_all_sanity(train_variants=train, test_variants=test)
    assert isinstance(report, SanityReport)
    assert len(report.outcomes) == 5
    # No standardizer, no LD, no manuscript → expect mostly N/A + P1 PASS
    by_name = {o.name: o.status for o in report.outcomes}
    assert by_name["P1_locus_leak"] == "PASS"
    assert by_name["P2_ld_panel"] == "N/A"
    assert by_name["P4_no_p_as_significance"] == "N/A"
    assert by_name["P5_ag_standardization"] == "N/A"


def test_sanity_report_to_run_log_record() -> None:
    train = pl.DataFrame({"chromosome": ["chr1"], "position": [1_000_000]})
    test = pl.DataFrame({"chromosome": ["chr8"], "position": [5_000_000]})
    report = run_all_sanity(train_variants=train, test_variants=test)
    rec = report.to_run_log_record(extra={"phase": "M3"})
    assert "P1_locus_leak" in rec
    assert rec["P1_locus_leak"]["status"] == "PASS"
    assert rec["phase"] == "M3"
