"""P1-P5 sanity-check suite — orchestration + individual checks."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from epispectra.features.standardize import PerModalityStandardizer
from epispectra.stats.sanity import (
    SanityReport,
    g1_graph_available,
    g2_laplacian_valid,
    g3_heat_features_finite,
    g4_variant_node_coverage,
    p1_locus_leak_check,
    p2_ld_panel_check,
    p3b_padding_contribution_check,
    p4_no_p_as_significance,
    p5_standardization_check,
    p6_boundary_audit,
    run_all_sanity,
)
from epispectra.stats.sanity_inputs import build_sanity_inputs_synthetic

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
    # v2.1 + ResearcherC: 7 P-checks + 4 G-checks = 11 outcomes total.
    assert len(report.outcomes) == 11
    by_name = {o.name: o.status for o in report.outcomes}
    assert by_name["P1_locus_leak"] == "PASS"
    assert by_name["P2_ld_panel"] == "N/A"
    assert by_name["P3b_padding_contribution"] == "N/A"
    assert by_name["P4_no_p_as_significance"] == "N/A"
    assert by_name["P5_ag_standardization"] == "N/A"
    assert by_name["P6_boundary_audit"] == "N/A"
    assert by_name["G1_graph_available"] == "N/A"
    assert by_name["G2_laplacian_valid"] == "N/A"
    assert by_name["G3_heat_features_finite"] == "N/A"
    assert by_name["G4_variant_node_coverage"] == "N/A"


# ----- G1-G4 graph sanity gates -----


def test_g1_graph_available_passes_on_synthetic_graph() -> None:
    inputs = build_sanity_inputs_synthetic()
    out = g1_graph_available(inputs.graph)
    assert out.status == "PASS"
    assert out.details["n_nodes"] == 4


def test_g1_graph_available_na_on_none() -> None:
    assert g1_graph_available(None).status == "N/A"


def test_g2_laplacian_valid_passes_on_synthetic() -> None:
    inputs = build_sanity_inputs_synthetic()
    out = g2_laplacian_valid(inputs.graph)
    assert out.status == "PASS"
    assert out.details["symmetric"] is True
    assert out.details["psd"] is True


def test_g3_finite_passes_on_finite_dict() -> None:
    assert g3_heat_features_finite({"graph__energy": 0.5}).status == "PASS"
    assert g3_heat_features_finite({"graph__energy": float("nan")}).status == "FAIL"
    assert g3_heat_features_finite(None).status == "N/A"


def test_g4_coverage_passes_above_threshold() -> None:
    assert g4_variant_node_coverage(0.95).status == "PASS"
    assert g4_variant_node_coverage(0.5).status == "FAIL"
    assert g4_variant_node_coverage(None).status == "N/A"


# ----- Full v2.1 + ResearcherC: no-N/A integration -----


def test_run_all_sanity_with_synthetic_inputs_yields_no_na() -> None:
    """All 11 checks PASS when every kwarg is fed by build_sanity_inputs_synthetic."""
    s = PerModalityStandardizer()
    s.fit(pl.DataFrame({"ag_rna__bin_0": np.random.default_rng(0).standard_normal(100)}), fold_id=0)

    inputs = build_sanity_inputs_synthetic(seed=42)
    # Fabricate a SHAP-report-style manuscript that doesn't trip P4.
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        from pathlib import Path as _P

        manuscript = _P(tmp) / "shap_report.md"
        manuscript.write_text(
            "# SHAP Explanation Report\nSHAP magnitudes are attribution scores, not p-values.\n",
            encoding="utf-8",
        )

        train = pl.DataFrame({"chromosome": ["chr1", "chr2"], "position": [1_000_000, 2_000_000]})
        test = pl.DataFrame({"chromosome": ["chr8"], "position": [5_000_000]})
        report = run_all_sanity(
            train_variants=train,
            test_variants=test,
            ld_matrix=inputs.ld_matrix,
            ld_n_ref=inputs.ld_n_ref,
            ld_panel_label=inputs.ld_panel_label,
            ld_ancestry_match=inputs.ld_ancestry_match,
            signals_per_tissue=inputs.signals_per_tissue,
            standardizer=s,
            standardizer_fit_fold_id_expected=0,
            manuscript_path=manuscript,
            padded_samples_per_tissue=inputs.padded_samples_per_tissue,
            boundary_audit_df=inputs.boundary_audit_df,
            graph=inputs.graph,
            variant_node_coverage=inputs.variant_node_coverage,
            graph_features_sample=inputs.graph_features_sample,
            p3_n_permutations=50,
        )
    statuses = {o.name: o.status for o in report.outcomes}
    na_keys = [k for k, v in statuses.items() if v == "N/A"]
    fail_keys = [k for k, v in statuses.items() if v == "FAIL"]
    assert not na_keys, f"unexpected N/A: {na_keys}; full: {statuses}"
    assert not fail_keys, f"unexpected FAIL: {fail_keys}; full: {statuses}"
    assert len(report.outcomes) == 11


# ----- P3(ii) padding-contribution -----


def test_p3b_empty_samples_returns_na() -> None:
    out = p3b_padding_contribution_check({})
    assert out.status == "N/A"


def test_p3b_passes_when_all_below_threshold() -> None:
    # Build a constant-pad synthetic signal that mean-subtracts to ~0; ratio is
    # naturally <= 0.05 for any sensible biology baseline.
    rng = np.random.default_rng(0)
    inbounds = 0.3 + 0.05 * rng.standard_normal(900).astype(np.float64)
    pad_value = float(inbounds.mean())
    pad_right = 100
    padded = np.concatenate([inbounds, np.full(pad_right, pad_value)])
    samples = {"IMR90": [(padded, 0, pad_right, pad_value)]}
    out = p3b_padding_contribution_check(samples)
    assert out.status == "PASS"
    per_tissue = out.details["per_tissue"]
    assert per_tissue["IMR90"]["n_samples"] == 1
    assert per_tissue["IMR90"]["fail_fraction"] == 0.0


# ----- P6 boundary audit -----


def test_p6_with_no_truncated_returns_na() -> None:
    out = p6_boundary_audit(None)
    assert out.status == "N/A"


def test_p6_writes_audit_parquet(tmp_path) -> None:
    df = pl.DataFrame(
        {
            "variant_id": ["chr16_89911074_C_T"],
            "tissue": ["IMR90"],
            "coverage_frac": [0.927],
            "pad_strategy": ["chrom_baseline"],
            "pad_baseline": [0.42],
            "pad_left_bins": [0],
            "pad_right_bins": [73],
        }
    )
    out = p6_boundary_audit(df, output_dir=tmp_path)
    assert out.status == "PASS"
    audit_path = out.details["audit_path"]
    assert audit_path.endswith(".parquet")
    assert out.details["n_truncated_variants"] == 1
    assert out.details["per_tissue_truncated_counts"]["IMR90"] == 1


def test_sanity_report_to_run_log_record() -> None:
    train = pl.DataFrame({"chromosome": ["chr1"], "position": [1_000_000]})
    test = pl.DataFrame({"chromosome": ["chr8"], "position": [5_000_000]})
    report = run_all_sanity(train_variants=train, test_variants=test)
    rec = report.to_run_log_record(extra={"phase": "M3"})
    assert "P1_locus_leak" in rec
    assert rec["P1_locus_leak"]["status"] == "PASS"
    assert rec["phase"] == "M3"
