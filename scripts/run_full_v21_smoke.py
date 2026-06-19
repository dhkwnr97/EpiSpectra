r"""End-to-end smoke harness for the v2.1 + ResearcherC sanity suite.

Runs the full sanity loop on baked-in synthetic data — no BigWigs, no R,
no LD panels, no AlphaGenome inference.  Exits 0 if all 11 checks PASS,
non-zero on any N/A or FAIL.  Use it as a developer "is my install OK?"
gate after dependency changes.

    uv run python scripts/run_full_v21_smoke.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import polars as pl
import typer

from epispectra.features.standardize import PerModalityStandardizer
from epispectra.reporting.markdown_report import render_run_report
from epispectra.reporting.run_outputs import write_all_run_outputs
from epispectra.stats.sanity import run_all_sanity
from epispectra.stats.sanity_inputs import build_sanity_inputs_synthetic
from epispectra.util.logging import get_logger

_LOG = get_logger("run_full_v21_smoke")
app = typer.Typer(no_args_is_help=False)


@app.command()
def run(
    out_root: Path | None = typer.Option(
        None,
        "--out-root",
        help="If set, write sanity_checks.json + report.md under this dir.",
    ),
    seed: int = typer.Option(42, "--seed"),
) -> None:
    """Run the smoke harness; exit 0 iff every check PASSes."""
    inputs = build_sanity_inputs_synthetic(seed=seed)

    standardizer = PerModalityStandardizer()
    standardizer.fit(
        pl.DataFrame({"ag_rna__bin_0": np.random.default_rng(seed).standard_normal(100)}),
        fold_id=0,
    )

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        manuscript = tmp_path / "shap_report.md"
        manuscript.write_text(
            "# SHAP Explanation Report\n"
            "These attribution scores describe contribution to the point "
            "prediction.  They are not hypothesis-test outputs.\n",
            encoding="utf-8",
        )

        train = pl.DataFrame({"chromosome": ["chr1"], "position": [1_000_000]})
        test = pl.DataFrame({"chromosome": ["chr8"], "position": [5_000_000]})
        report = run_all_sanity(
            train_variants=train,
            test_variants=test,
            ld_matrix=inputs.ld_matrix,
            ld_n_ref=inputs.ld_n_ref,
            ld_panel_label=inputs.ld_panel_label,
            ld_ancestry_match=inputs.ld_ancestry_match,
            signals_per_tissue=inputs.signals_per_tissue,
            standardizer=standardizer,
            standardizer_fit_fold_id_expected=0,
            manuscript_path=manuscript,
            padded_samples_per_tissue=inputs.padded_samples_per_tissue,
            boundary_audit_df=inputs.boundary_audit_df,
            graph=inputs.graph,
            variant_node_coverage=inputs.variant_node_coverage,
            graph_features_sample=inputs.graph_features_sample,
        )

        # Pretty per-check table to stdout.
        print(f"{'name':<32} {'status':<6}  details")
        print("-" * 80)
        n_na = n_fail = 0
        for o in report.outcomes:
            status = o.status
            if status == "N/A":
                n_na += 1
            elif status == "FAIL":
                n_fail += 1
            print(f"{o.name:<32} {status:<6}  {o.details}")
        print("-" * 80)
        print(
            f"total: {len(report.outcomes)}  pass: "
            f"{len(report.outcomes) - n_na - n_fail}  n/a: {n_na}  fail: {n_fail}"
        )

        if out_root is not None:
            out_root.mkdir(parents=True, exist_ok=True)
            write_all_run_outputs(
                outdir=out_root,
                metrics={"auprc": 1.0, "auroc": 1.0, "backend": "smoke"},
                variant_ids=["syn_v0"],
                tissues=["tissue_0"],
                labels=np.array([1], dtype=np.int64),
                probs_pos=np.array([0.9], dtype=np.float64),
                prediction_sets=np.array([[False, True]], dtype=bool),
                coverage_df=pl.DataFrame({"tissue": ["tissue_0"], "coverage": [1.0]}),
                sanity_report=report,
            )
            render_run_report(out_root, out_root / "report.md")

        if n_na > 0 or n_fail > 0:
            _LOG.error("smoke FAILED — N/A=%d, FAIL=%d", n_na, n_fail)
            sys.exit(2)
        _LOG.info("smoke PASS — all 11 checks PASS")


if __name__ == "__main__":
    app()
