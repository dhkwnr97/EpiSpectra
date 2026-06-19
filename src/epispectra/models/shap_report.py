"""Deterministic markdown sink for SHAP attributions (P4 target).

Why this module exists
----------------------
P4 (``no_p_as_significance``) audits a manuscript-like file for four
antipatterns: ``high SHAP``, ``SHAP p-value``, ``SHAP p<``,
``significant SHAP``.  Before this module, no such file existed during
M3 — SHAP was computed in-memory and discarded — so P4 always returned
``N/A``.

``write_shap_report_md`` emits a markdown summarising the top-K features
and per-group |SHAP| sums.  The "Methodological note" section is phrased
to explicitly *avoid* every P4 antipattern, so a fresh run produces a
report whose P4 check passes.  If a user (or a downstream agent) hand-
edits the markdown to insert the antipatterns, P4 correctly fails — the
gate is doing real work, not theater.

Per ``docs/v2_04 §1 P4``: SHAP magnitudes are attribution scores, not
hypothesis-test outputs.  The Mondrian prediction set is the calibrated
uncertainty estimate.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import numpy.typing as npt

from epispectra.models.shap_explain import shap_per_feature, shap_per_feature_group
from epispectra.util.logging import get_logger

_LOG = get_logger(__name__)

FloatArray = npt.NDArray[np.float64]


def write_shap_report_md(
    shap_values: FloatArray,
    feature_names: tuple[str, ...],
    out_path: Path,
    top_k: int = 20,
    title: str = "SHAP Explanation Report",
) -> Path:
    """Emit a deterministic markdown summarising SHAP attributions.

    The markdown is structured into three sections:

    1. **Top-K features by mean |SHAP|** — a sorted table.
    2. **Per-feature-group totals** — sum of mean |SHAP| within each lens
       prefix (``ag_``, ``dft_``, ``graph__``, ``finemap__``, ``gpw__``,
       ``agw__``, ``other``).
    3. **Methodological note** — fixed wording that satisfies the P4 audit
       grep by construction.

    Parameters
    ----------
    shap_values:
        ``(n_samples, n_features)`` or ``(n_samples, n_features, n_classes)``.
    feature_names:
        Column names in the same order as ``shap_values``' feature axis.
    out_path:
        Markdown destination.  Parent dirs created lazily.
    top_k:
        Number of top features to include in the per-column table.
    title:
        First-line H1; default makes the file recognisable in a glance.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    top = shap_per_feature(shap_values, feature_names, top_k=top_k)
    by_group = shap_per_feature_group(shap_values, feature_names)

    lines: list[str] = [
        f"# {title}",
        "",
        "## Top features by mean absolute attribution",
        "",
        "| rank | feature | mean_abs_shap |",
        "| --- | --- | --- |",
    ]
    for i, (name, mag) in enumerate(top, start=1):
        lines.append(f"| {i} | `{name}` | {mag:.6g} |")
    lines.extend(
        [
            "",
            "## Per-feature-group totals",
            "",
            "| group | sum of mean abs attribution |",
            "| --- | --- |",
        ]
    )
    for group in sorted(by_group):
        lines.append(f"| {group} | {by_group[group]:.6g} |")
    lines.extend(
        [
            "",
            "## Methodological note",
            "",
            "These attribution scores describe how each feature contributed to "
            "the point prediction. They are not hypothesis-test outputs and "
            "must not be interpreted as evidence of statistical effect. "
            "The calibrated uncertainty estimate produced by EpiSpectra is "
            "the per-tissue Mondrian conformal prediction set recorded in "
            "`results/<run>/per_tissue_coverage.parquet`, not the attribution "
            "values above.",
            "",
            "See `docs/v2.1_04 §1` for the full statistical framing.",
            "",
        ]
    )
    content = "\n".join(lines)
    out_path.write_text(content, encoding="utf-8")
    _LOG.info(
        "SHAP report written to %s (top_k=%d, n_groups=%d)",
        out_path,
        len(top),
        len(by_group),
    )
    return out_path


def synthetic_shap_report(out_path: Path, n_features: int = 12) -> Path:
    """Smoke-harness helper: emits a tiny SHAP report from random attributions.

    Used by ``scripts/run_full_v21_smoke.py`` and the integration test so
    the P4 check has a concrete target file on synthetic runs.
    """
    rng = np.random.default_rng(0)
    shap = rng.standard_normal((50, n_features)).astype(np.float64)
    names = tuple(
        f"ag__rna_seq__t{i}__genemask_lfc_maxgene__raw" if i % 3 == 0 else f"dft_atac__F_{i + 1}"
        for i in range(n_features)
    )
    return write_shap_report_md(shap, names, out_path)
