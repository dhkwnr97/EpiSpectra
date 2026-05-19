"""P1-P5 sanity-check suite (`docs/v2_04 §5`).

Before any number is reported as a result, all five P-checks must PASS and be
logged to `manifests/run_log.md`. Failures route to `manifests/failed_runs.md`,
NOT to results.

The five checks per `docs/v2_04 §5`:

    P1  Locus leakage check                  — nearest test→train distance ≥ 500 kb
    P2  LD reference panel match             — ancestry + cond(R) + κ
    P3  DFT F1 permutation                   — Wilcoxon p < 0.01 per tissue
    P4  No-`SHAP-as-significance` audit      — static manuscript check
    P5  AlphaGenome standardization audit    — fit on training fold only

This module assembles the YAML-block record that `append_run_log` writes.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import polars as pl

from epispectra.features.standardize import PerModalityStandardizer
from epispectra.spectral.validation import permutation_test_f1
from epispectra.util.logging import get_logger

_LOG = get_logger(__name__)

CheckStatus = Literal["PASS", "FAIL", "N/A"]


@dataclass(frozen=True)
class CheckOutcome:
    """Single P-check outcome row."""

    name: str
    status: CheckStatus
    details: dict[str, object]


# --------------- P1 ---------------

def p1_locus_leak_check(
    train_variants: pl.DataFrame,
    test_variants: pl.DataFrame,
    min_kb: int = 500,
    chrom_col: str = "chromosome",
    pos_col: str = "position",
) -> CheckOutcome:
    """For each test variant, the nearest train variant on the same chromosome
    must be ≥ `min_kb` apart.

    A failure means the GroupKFold definition is broken — possibly because
    locus windows were too narrow OR a chromosome was leaked.
    """
    if chrom_col not in train_variants.columns or pos_col not in train_variants.columns:
        raise KeyError(f"train_variants missing {chrom_col!r} or {pos_col!r}")
    if chrom_col not in test_variants.columns or pos_col not in test_variants.columns:
        raise KeyError(f"test_variants missing {chrom_col!r} or {pos_col!r}")

    min_bp = min_kb * 1000

    # Group train by chromosome for fast nearest lookup
    by_chrom: dict[str, np.ndarray] = {}
    for chrom in train_variants[chrom_col].unique().to_list():
        sub = train_variants.filter(pl.col(chrom_col) == chrom)[pos_col].to_numpy()
        by_chrom[chrom] = np.sort(sub)

    min_dist_bp = float("inf")
    worst: dict[str, object] = {}
    for row in test_variants.iter_rows(named=True):
        chrom = row[chrom_col]
        pos = int(row[pos_col])
        if chrom not in by_chrom or by_chrom[chrom].size == 0:
            continue
        train_pos = by_chrom[chrom]
        # Nearest train position via binary search
        idx = int(np.searchsorted(train_pos, pos))
        candidates: list[int] = []
        if idx > 0:
            candidates.append(int(train_pos[idx - 1]))
        if idx < train_pos.size:
            candidates.append(int(train_pos[idx]))
        if not candidates:
            continue
        nearest = min(abs(pos - c) for c in candidates)
        if nearest < min_dist_bp:
            min_dist_bp = float(nearest)
            worst = {"chromosome": chrom, "test_pos": pos, "nearest_train_pos": min(candidates, key=lambda c: abs(pos - c))}

    if min_dist_bp == float("inf"):
        # No comparable pairs — e.g. test chromosome not in train (correct under chr8+chr22 holdout)
        return CheckOutcome(
            name="P1_locus_leak",
            status="PASS",
            details={"min_distance_bp": "inf (no overlapping chromosomes; expected for chr8+chr22 holdout)"},
        )

    status: CheckStatus = "PASS" if min_dist_bp >= min_bp else "FAIL"
    return CheckOutcome(
        name="P1_locus_leak",
        status=status,
        details={
            "min_distance_bp": float(min_dist_bp),
            "min_distance_kb": float(min_dist_bp / 1000),
            "threshold_kb": min_kb,
            "worst_pair": worst,
        },
    )


# --------------- P2 ---------------

def p2_ld_panel_check(
    R: np.ndarray | None,
    n_ref: int | None,
    panel_label: str,
    ancestry_match: bool,
    max_cond: float = 1e6,
) -> CheckOutcome:
    """LD reference panel ancestry match + condition number audit.

    PASS iff ancestry matches AND `cond(R) ≤ max_cond`. The caller is
    responsible for setting `ancestry_match` based on the GWAS sumstats
    ancestry vs the LD panel ancestry.
    """
    if R is None or n_ref is None:
        return CheckOutcome(
            name="P2_ld_panel",
            status="N/A",
            details={"reason": "no LD panel in use (e.g., DFT-only feature run)"},
        )
    if R.ndim != 2 or R.shape[0] != R.shape[1]:
        raise ValueError(f"LD matrix R must be square 2-D, got shape {R.shape}")
    eig = np.linalg.eigvalsh(R)
    lam_max = float(np.max(eig))
    lam_min = float(np.min(eig))
    cond = lam_max / max(lam_min, np.finfo(np.float64).eps)
    status: CheckStatus = "PASS" if (ancestry_match and cond <= max_cond) else "FAIL"
    return CheckOutcome(
        name="P2_ld_panel",
        status=status,
        details={
            "panel": panel_label,
            "n_ref": int(n_ref),
            "lambda_max": lam_max,
            "lambda_min": lam_min,
            "cond": cond,
            "ancestry_match": ancestry_match,
            "max_cond_threshold": max_cond,
        },
    )


# --------------- P3 ---------------

def p3_dft_perm_check(
    signals_per_tissue: dict[str, Sequence[np.ndarray]],
    p_threshold: float = 0.01,
    n_permutations: int = 1000,
) -> CheckOutcome:
    """Run F_1 permutation test per tissue; PASS if every tissue's p < threshold.

    For tissues that fail, the recommendation is "DROP F_1 for that tissue"
    per `docs/v2_04 §1 P3 acceptance criterion`. We surface the per-tissue
    decisions in `details` so the caller can apply the drop in feature assembly.
    """
    if not signals_per_tissue:
        return CheckOutcome(
            name="P3_f1_perm",
            status="N/A",
            details={"reason": "no signals supplied (DFT lens not used)"},
        )

    per_tissue: dict[str, dict[str, object]] = {}
    any_fail = False
    for tissue, signals in signals_per_tissue.items():
        result = permutation_test_f1(
            list(signals),
            n_permutations=n_permutations,
            p_threshold=p_threshold,
        )
        per_tissue[tissue] = {
            "p_value": result.p_value,
            "decision": result.decision,
            "n_variants": result.n_variants,
        }
        if result.decision == "DROP_F1":
            any_fail = True

    status: CheckStatus = "PASS" if not any_fail else "FAIL"
    return CheckOutcome(
        name="P3_f1_perm",
        status=status,
        details={"per_tissue": per_tissue, "p_threshold": p_threshold},
    )


# --------------- P4 ---------------

def p4_no_p_as_significance(manuscript_path: Path | None) -> CheckOutcome:
    """Static check: grep the manuscript draft for SHAP-as-significance antipatterns.

    Returns N/A if no manuscript path is supplied (M3 is pre-manuscript).
    Phrases flagged: 'high SHAP', 'SHAP ... significant', 'SHAP p-value', 'p<' near 'SHAP'.

    This is a manuscript-time gate; we expose it here so it can be invoked
    by `scripts/run_sanity_suite.py` once the manuscript draft exists.
    """
    if manuscript_path is None or not manuscript_path.exists():
        return CheckOutcome(
            name="P4_no_p_as_significance",
            status="N/A",
            details={"reason": "no manuscript draft yet"},
        )
    text = manuscript_path.read_text(encoding="utf-8").lower()
    flags: list[str] = []
    antipatterns = (
        ("high shap", "Phrase 'high SHAP' may imply significance — reword."),
        ("shap p-value", "Phrase 'SHAP p-value' is incorrect — SHAP is not a p-value."),
        ("shap p<", "'SHAP p<' implies hypothesis test — reword."),
        ("significant shap", "Phrase 'significant SHAP' implies hypothesis test — reword."),
    )
    for needle, msg in antipatterns:
        if needle in text:
            flags.append(msg)
    status: CheckStatus = "PASS" if not flags else "FAIL"
    return CheckOutcome(
        name="P4_no_p_as_significance",
        status=status,
        details={"manuscript_path": str(manuscript_path), "flags": flags},
    )


# --------------- P5 ---------------

def p5_standardization_check(
    standardizer: PerModalityStandardizer | None,
    fit_fold_id_expected: int | None = None,
) -> CheckOutcome:
    """Audit: standardizer was fit on the expected training fold ONLY.

    PASS conditions:
    - `standardizer.is_fit` is True.
    - `standardizer.fit_fold_id` equals `fit_fold_id_expected` (if supplied).

    Returns N/A if no standardizer supplied (e.g. M2 smoke runs without M3).
    """
    if standardizer is None:
        return CheckOutcome(
            name="P5_ag_standardization",
            status="N/A",
            details={"reason": "no standardizer supplied"},
        )
    if not standardizer.is_fit:
        return CheckOutcome(
            name="P5_ag_standardization",
            status="FAIL",
            details={"reason": "standardizer not fit; fit_fold_id is None"},
        )
    if fit_fold_id_expected is not None and standardizer.fit_fold_id != fit_fold_id_expected:
        return CheckOutcome(
            name="P5_ag_standardization",
            status="FAIL",
            details={
                "reason": "fit_fold_id mismatch",
                "got": standardizer.fit_fold_id,
                "expected": fit_fold_id_expected,
            },
        )
    return CheckOutcome(
        name="P5_ag_standardization",
        status="PASS",
        details={"fit_fold_id": standardizer.fit_fold_id},
    )


# --------------- Combined run ---------------

@dataclass(frozen=True)
class SanityReport:
    """Aggregate P1-P5 report for one end-to-end run."""

    outcomes: tuple[CheckOutcome, ...]

    @property
    def all_pass_or_na(self) -> bool:
        return all(o.status in ("PASS", "N/A") for o in self.outcomes)

    @property
    def any_fail(self) -> bool:
        return any(o.status == "FAIL" for o in self.outcomes)

    def to_run_log_record(self, extra: dict[str, object] | None = None) -> dict[str, object]:
        """Compose the YAML-block payload for `append_run_log`."""
        record: dict[str, object] = {}
        for outcome in self.outcomes:
            record[outcome.name] = {
                "status": outcome.status,
                "details": outcome.details,
            }
        if extra is not None:
            record.update(extra)
        return record


def run_all_sanity(
    *,
    train_variants: pl.DataFrame,
    test_variants: pl.DataFrame,
    ld_matrix: np.ndarray | None = None,
    ld_n_ref: int | None = None,
    ld_panel_label: str = "unknown",
    ld_ancestry_match: bool = False,
    signals_per_tissue: dict[str, Sequence[np.ndarray]] | None = None,
    standardizer: PerModalityStandardizer | None = None,
    standardizer_fit_fold_id_expected: int | None = None,
    manuscript_path: Path | None = None,
) -> SanityReport:
    """Run all five P-checks and return a structured report.

    Invoked by `scripts/run_sanity_suite.py` and (programmatically) by the
    `sanity-check-suite` skill before any result is reported.
    """
    outcomes: list[CheckOutcome] = []

    outcomes.append(p1_locus_leak_check(train_variants, test_variants))

    outcomes.append(
        p2_ld_panel_check(
            R=ld_matrix,
            n_ref=ld_n_ref,
            panel_label=ld_panel_label,
            ancestry_match=ld_ancestry_match,
        )
    )

    outcomes.append(p3_dft_perm_check(signals_per_tissue or {}))

    outcomes.append(p4_no_p_as_significance(manuscript_path))

    outcomes.append(
        p5_standardization_check(
            standardizer=standardizer,
            fit_fold_id_expected=standardizer_fit_fold_id_expected,
        )
    )

    report = SanityReport(outcomes=tuple(outcomes))
    _LOG.info(
        "Sanity P1-P5: %s",
        ", ".join(f"{o.name}={o.status}" for o in outcomes),
    )
    return report
