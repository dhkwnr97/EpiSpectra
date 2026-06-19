"""Markdown report writer for the M4 ablation result.

Lands at `intfiles/phase_5_ablation_report.md` per `docs/implementation_roadmap.md §5.5`.

The report has four sections:

1. Header — run-time metadata (seed, n_boot, dataset hash).
2. Per-config table — config_id, name, mean_auprc, fold_auprc, lens_summary.
3. Contrast table — A0 vs A_k, delta_mean, 95% CI, p_raw, p_bonferroni, decision.
4. Recommendation — text following `docs/v2_06 §6` decision criteria.
"""

from __future__ import annotations

from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path

import polars as pl

from epispectra.ablation.compare import acceptance_decision
from epispectra.ablation.configs import AblationConfig
from epispectra.ablation.matrix import ABLATIONS
from epispectra.ablation.runner import AblationResult


def _fmt_float(x: float, digits: int = 4) -> str:
    if x != x:  # NaN
        return "NaN"
    return f"{x:.{digits}f}"


def _per_config_table(
    results: dict[str, AblationResult],
    configs: dict[str, AblationConfig] = ABLATIONS,
) -> str:
    lines = [
        "| Config | Name | Mean AUPRC | Per-fold AUPRC | Lens summary | Error |",
        "|--------|------|------------|----------------|--------------|-------|",
    ]
    for cid in sorted(results):
        r = results[cid]
        cfg = configs.get(cid)
        if r.error is not None or r.n_folds == 0:
            mean_str = "—"
            folds_str = "—"
        else:
            mean_str = _fmt_float(r.mean_auprc())
            folds_str = ", ".join(_fmt_float(x) for x in r.fold_auprc.tolist())
        name = cfg.name if cfg is not None else r.config_id
        lens = cfg.lens_summary() if cfg is not None else ""
        err = r.error or ""
        lines.append(f"| {r.config_id} | {name} | {mean_str} | {folds_str} | {lens} | {err} |")
    return "\n".join(lines)


def _contrast_table(contrast_df: pl.DataFrame) -> str:
    if contrast_df.height == 0:
        return "_(no contrasts; A0 not available)_"
    lines = [
        "| Contrast | Δ mean | 95% CI | p (one-sided) | p (Bonferroni) | n_folds |",
        "|----------|--------|---------|---------------|-----------------|---------|",
    ]
    for row in contrast_df.iter_rows(named=True):
        delta = _fmt_float(float(row["delta_mean"]))
        lo = _fmt_float(float(row["ci_low_95"]))
        hi = _fmt_float(float(row["ci_high_95"]))
        p_raw = _fmt_float(float(row["p_value_one_sided"]))
        p_bonf = _fmt_float(float(row["p_value_bonferroni"]))
        lines.append(
            f"| {row['contrast']} | {delta} | [{lo}, {hi}] | {p_raw} | {p_bonf} | {row['n_folds']} |"
        )
    return "\n".join(lines)


def _decisions_block(contrast_df: pl.DataFrame) -> str:
    decisions = acceptance_decision(contrast_df)
    lines = ["| Config | Decision |", "|--------|----------|"]
    for cid in sorted(decisions):
        lines.append(f"| {cid} | {decisions[cid]} |")
    return "\n".join(lines)


def _spectral_trinity_verdict(contrast_df: pl.DataFrame) -> str:
    decisions = acceptance_decision(contrast_df)
    lens_contrasts = ("A2a", "A2b", "A2c", "A3", "A4")
    if all(decisions.get(c) == "PASS (lens contributes)" for c in lens_contrasts):
        return (
            "**Spectral-trinity claim SUPPORTED**: A2a (−GPW), A2b (−AGW), "
            "A2c (−L1a SuSiE-RSS), A3 (−DFT), A4 (−heat) each show "
            "ΔAUPRC ≥ 1 pp with Bonferroni-corrected p < 0.05. "
            "Per `docs/v3_06 §6`: proceed to manuscript."
        )
    failing = [c for c in lens_contrasts if decisions.get(c) != "PASS (lens contributes)"]
    n_fail = len(failing)
    if n_fail == 1:
        return (
            f"**One lens did not clear the 1 pp threshold ({failing[0]})**. "
            "Per `docs/v3_06 §6`: reframe in the manuscript as "
            "'spectral pair + complementary feature group'. Do NOT silently drop the lens."
        )
    return (
        f"**{n_fail} lenses below threshold ({', '.join(failing)})**. "
        "Per `docs/v3_06 §6`: pause and run a design review before proceeding "
        "to the case-study writeups. Consider the branch suggestions in "
        "`docs/known_caveats.md`."
    )


def write_ablation_report(
    results: dict[str, AblationResult],
    contrast_df: pl.DataFrame,
    out_path: Path = Path("intfiles/phase_5_ablation_report.md"),
    *,
    n_boot: int,
    seed: int,
    dataset_label: str = "epispectra_data/processed/features/all.parquet",
    extra_notes: Iterable[str] = (),
) -> Path:
    """Write the M4 ablation report to disk.

    Idempotent: overwrites the file at `out_path`.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    now_iso = datetime.now(tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")

    header = (
        f"# M4 ablation report\n\n"
        f"- Timestamp: {now_iso}\n"
        f"- Dataset: `{dataset_label}`\n"
        f"- Bootstrap resamples: {n_boot}\n"
        f"- Seed: {seed}\n"
        f"- Configs evaluated: {sorted(results)}\n"
    )

    sections = [
        header,
        "## §1 — Per-config AUPRC across folds",
        _per_config_table(results),
        "",
        "## §2 — Contrasts A0 vs A_k (paired bootstrap, Bonferroni-corrected)",
        _contrast_table(contrast_df),
        "",
        "## §3 — Decisions per `docs/v2_06 §6`",
        _decisions_block(contrast_df),
        "",
        "## §4 — Verdict",
        _spectral_trinity_verdict(contrast_df),
    ]
    if extra_notes:
        sections += ["", "## §5 — Notes", *list(extra_notes)]

    out_path.write_text("\n".join(sections) + "\n", encoding="utf-8")
    return out_path
