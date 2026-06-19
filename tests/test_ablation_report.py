"""Markdown report writer — file content + verdict logic."""

from __future__ import annotations

from pathlib import Path

import polars as pl

from epispectra.ablation.report import write_ablation_report
from epispectra.ablation.runner import AblationResult, FoldOutcome


def _fake_result(config_id: str, auprcs: list[float], error: str | None = None) -> AblationResult:
    outcomes = tuple(
        FoldOutcome(
            fold=i,
            auprc=v,
            auroc=0.5,
            ece_before_cp=0.1,
            per_tissue_coverage_pass_fraction=0.9,
            n_train=100,
            n_val=20,
            elapsed_s=0.5,
        )
        for i, v in enumerate(auprcs)
    )
    return AblationResult(config_id=config_id, fold_outcomes=outcomes, error=error)


def test_report_contains_every_section(tmp_path: Path) -> None:
    results = {
        "A0": _fake_result("A0", [0.85, 0.86, 0.87, 0.88, 0.84]),
        "A2": _fake_result("A2", [0.70, 0.72, 0.69, 0.73, 0.71]),
    }
    contrast = pl.DataFrame(
        {
            "contrast": ["A0 vs A2"],
            "config_id": ["A2"],
            "delta_mean": [0.16],
            "ci_low_95": [0.14],
            "ci_high_95": [0.18],
            "p_value_one_sided": [0.001],
            "p_value_bonferroni": [0.005],
            "n_folds": [5],
        }
    )

    out = tmp_path / "report.md"
    write_ablation_report(
        results,
        contrast,
        out_path=out,
        n_boot=1000,
        seed=42,
        dataset_label="dummy.parquet",
    )

    text = out.read_text(encoding="utf-8")
    assert "M4 ablation report" in text
    assert "§1 — Per-config AUPRC" in text
    assert "§2 — Contrasts" in text
    assert "§3 — Decisions" in text
    assert "§4 — Verdict" in text
    # Per-config row for A0 shows mean AUPRC
    assert "0.8600" in text  # mean of [0.85, 0.86, 0.87, 0.88, 0.84]
    # Decision text for A2
    assert "PASS" in text


def test_report_handles_errored_config(tmp_path: Path) -> None:
    results = {
        "A0": _fake_result("A0", [0.85, 0.86, 0.87]),
        "A2": _fake_result("A2", [], error="boom"),
    }
    contrast = pl.DataFrame(
        {
            "contrast": ["A0 vs A2"],
            "config_id": ["A2"],
            "delta_mean": [float("nan")],
            "ci_low_95": [float("nan")],
            "ci_high_95": [float("nan")],
            "p_value_one_sided": [float("nan")],
            "p_value_bonferroni": [float("nan")],
            "n_folds": [0],
        }
    )
    out = tmp_path / "report.md"
    write_ablation_report(
        results,
        contrast,
        out_path=out,
        n_boot=1000,
        seed=42,
    )
    text = out.read_text(encoding="utf-8")
    assert "boom" in text  # error surfaces in per-config table
    assert "NaN" in text or "—" in text


def test_verdict_supported_when_three_lenses_pass(tmp_path: Path) -> None:
    """All three lens contrasts pass → SUPPORTED verdict."""
    results = {
        "A0": _fake_result("A0", [0.85, 0.86, 0.87, 0.88, 0.84]),
        "A2": _fake_result("A2", [0.70, 0.72, 0.69, 0.73, 0.71]),
        "A3": _fake_result("A3", [0.71, 0.73, 0.70, 0.74, 0.72]),
        "A4": _fake_result("A4", [0.72, 0.74, 0.71, 0.75, 0.73]),
    }
    contrast = pl.DataFrame(
        {
            "contrast": ["A0 vs A2", "A0 vs A3", "A0 vs A4"],
            "config_id": ["A2", "A3", "A4"],
            "delta_mean": [0.15, 0.14, 0.13],
            "ci_low_95": [0.13, 0.12, 0.11],
            "ci_high_95": [0.17, 0.16, 0.15],
            "p_value_one_sided": [0.001, 0.001, 0.001],
            "p_value_bonferroni": [0.005, 0.005, 0.005],
            "n_folds": [5, 5, 5],
        }
    )
    out = tmp_path / "report.md"
    write_ablation_report(
        results,
        contrast,
        out_path=out,
        n_boot=1000,
        seed=42,
    )
    text = out.read_text(encoding="utf-8")
    assert "SUPPORTED" in text


def test_verdict_reframe_when_one_lens_fails(tmp_path: Path) -> None:
    """One contrast non-significant → reframe verdict."""
    results = {
        "A0": _fake_result("A0", [0.85] * 5),
        "A2": _fake_result("A2", [0.70] * 5),
        "A3": _fake_result("A3", [0.71] * 5),
        "A4": _fake_result("A4", [0.849] * 5),  # near-zero effect
    }
    contrast = pl.DataFrame(
        {
            "contrast": ["A0 vs A2", "A0 vs A3", "A0 vs A4"],
            "config_id": ["A2", "A3", "A4"],
            "delta_mean": [0.15, 0.14, 0.001],
            "ci_low_95": [0.13, 0.12, -0.01],
            "ci_high_95": [0.17, 0.16, 0.012],
            "p_value_one_sided": [0.001, 0.001, 0.5],
            "p_value_bonferroni": [0.005, 0.005, 1.0],
            "n_folds": [5, 5, 5],
        }
    )
    out = tmp_path / "report.md"
    write_ablation_report(
        results,
        contrast,
        out_path=out,
        n_boot=1000,
        seed=42,
    )
    text = out.read_text(encoding="utf-8")
    assert (
        "reframe" in text.lower() or "one lens" in text.lower() or "below threshold" in text.lower()
    )
