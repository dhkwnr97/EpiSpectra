"""Render the per-run summary markdown from run artifacts (ResearcherC §E).

Reads ``<run_dir>/{metrics.json, sanity_checks.json,
per_tissue_coverage.parquet}`` and emits a six-section markdown:

1. Run metadata
2. Data provenance
3. Metrics
4. Biological interpretation
5. Sanity checks table (P1-P6 + G1-G4)
6. Limitations

Interpretation copy is template-driven (no LLM); tissue-mismatch goes here
as a single bullet per ResearcherC §F.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import polars as pl

from epispectra.util.logging import get_logger

_LOG = get_logger(__name__)


_BRAIN_TISSUES = frozenset({"BRAIN", "HIPPOCAMPUS", "CORTEX", "DLPFC"})


def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _load_json_list(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8"))


def _coverage_table(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return pl.read_parquet(path).to_dicts()


def _is_brain_relevant(tissues: list[str]) -> bool:
    return any(t.upper() in _BRAIN_TISSUES for t in tissues)


def render_run_report(
    run_dir: Path,
    out_path: Path,
    disease_context: str = "Alzheimer's disease",
) -> Path:
    """Render the per-run markdown report into ``out_path``.

    Missing artifacts produce explicit "(not available)" bullets so the
    reader sees what was and wasn't recorded, instead of a silently empty
    section.
    """
    metrics = _load_json(run_dir / "metrics.json")
    sanity = _load_json_list(run_dir / "sanity_checks.json")
    coverage = _coverage_table(run_dir / "per_tissue_coverage.parquet")

    tissues = sorted({str(r.get("tissue", "")) for r in coverage if r.get("tissue")})

    lines: list[str] = []
    # ----- 1. Run metadata -----
    lines += [
        "# EpiSpectra run summary",
        "",
        "## 1. Run metadata",
        "",
        f"- Run directory: `{run_dir}`",
        f"- Backend: {metrics.get('backend', 'unknown')}",
        f"- n_train: {metrics.get('n_train', 'unknown')}",
        f"- n_cal: {metrics.get('n_cal', 'unknown')}",
        f"- n_test: {metrics.get('n_test', 'unknown')}",
        f"- Tissues: {', '.join(tissues) if tissues else '(none recorded)'}",
        "",
        "## 2. Data provenance",
        "",
        "- AlphaGenome model version + per-modality logFC (see `manifests/data_versions.yaml`).",
        "- DFT lens: per-tissue BigWig binned at 1 kb over a 1 Mb variant-centered window.",
        "- Graph lens: Hi-C / mcool contact maps (E-P graph in `processed/graph/`).",
        "- L1a SuSiE-RSS fine-mapping: see `--finemap-fits-path` flag and the "
        "`compute_susie_rss_fits.py` run log entry.",
        "- L1b GPW + L2b AGW wavelet features: see `compute_wavelet_features.py`.",
        "",
        "## 3. Metrics",
        "",
        f"- AUPRC: {metrics.get('auprc', 'NA')}",
        f"- AUROC: {metrics.get('auroc', 'NA')}",
        f"- ECE (pre-CP): {metrics.get('ece_before_cp', 'NA')}",
        f"- Mondrian audit pass fraction: {metrics.get('mondrian_audit_pass_fraction', 'NA')}",
        "",
        "Per-tissue coverage:",
        "",
        "| tissue | coverage |",
        "| --- | --- |",
    ]
    for row in coverage:
        lines.append(
            f"| {row.get('tissue', '')} | {row.get('coverage', row.get('empirical_coverage', 'NA'))} |"
        )
    lines.append("")

    # ----- 4. Biological interpretation -----
    is_brain = _is_brain_relevant(tissues)
    lines += [
        "## 4. Biological interpretation",
        "",
        f"- Disease context: {disease_context}.",
        (
            "- Tissue match: brain-relevant tissue present in the calibration / test set."
            if is_brain
            else "- **Tissue mismatch**: the calibration / test tissues are non-brain. "
            f"Predictions for {disease_context} should be interpreted as a methodological "
            "demonstration, not as a brain regulatory result."
        ),
        "- Causal fine-mapping (L1a SuSiE-RSS) status: see P2 below; PASS implies "
        "an ancestry-matched LD panel was supplied and audited.",
        "- DFT chromatin instability: see P3 / P3b; F_1 permutation gates the high-freq lens.",
        "- Heat-kernel propagation: see G1-G4; G1 N/A means the graph was not loaded.",
        "- Mondrian conformal coverage is a calibration property, not a measure of "
        "biological correctness; high coverage does not imply biologically strong predictions.",
        "- Low AUPRC under class imbalance means disease-positive variants are recovered "
        "weakly relative to the negative pool, regardless of AUROC.",
        "",
        "## 5. Sanity checks",
        "",
        "| name | status | details |",
        "| --- | --- | --- |",
    ]
    for o in sanity:
        details = o.get("details", {})
        # Compact details to a single line for the table cell.
        if isinstance(details, dict):
            keys = list(details.keys())[:3]
            compact = ", ".join(f"{k}={details[k]}" for k in keys)
        else:
            compact = str(details)
        lines.append(f"| {o.get('name', '')} | {o.get('status', '')} | {compact} |")
    lines += [
        "",
        "## 6. Limitations",
        "",
        "- GWAS variants are LD-tagged, not necessarily causal; SuSiE-RSS PIPs and "
        "GPW posterior-wavelet features help disambiguate, but only when the LD "
        "reference panel matches the GWAS ancestry.",
        "- AlphaGenome score is a model output, not a calibrated probability.",
        "- Hi-C derived enhancer-promoter graphs are tissue-specific; coverage drops for "
        "variants outside the contact map.",
        "- ChromHMM / regulatory / conservation enrichment columns are scaffolded with "
        "NaN until per-tissue loaders are supplied; `enrichment_provenance` records the state.",
        "",
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")
    _LOG.info("run report written to %s (sections=6)", out_path)
    return out_path
