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
import numpy.typing as npt
import polars as pl

from epispectra.features.standardize import PerModalityStandardizer
from epispectra.spectral.validation import permutation_test_f1
from epispectra.stats.padding_contribution import padding_contribution_check
from epispectra.util.logging import get_logger
from epispectra.util.paths import BOUNDARY_AUDIT_DIR

_LOG = get_logger(__name__)

CheckStatus = Literal["PASS", "FAIL", "N/A"]
FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]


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
    by_chrom: dict[str, IntArray] = {}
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
            worst = {
                "chromosome": chrom,
                "test_pos": pos,
                "nearest_train_pos": min(candidates, key=lambda c: abs(pos - c)),
            }

    if min_dist_bp == float("inf"):
        # No comparable pairs — e.g. test chromosome not in train (correct under chr8+chr22 holdout)
        return CheckOutcome(
            name="P1_locus_leak",
            status="PASS",
            details={
                "min_distance_bp": "inf (no overlapping chromosomes; expected for chr8+chr22 holdout)"
            },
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
    R: FloatArray | None,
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
    signals_per_tissue: dict[str, Sequence[FloatArray]],
    p_threshold: float = 0.01,
    n_permutations: int = 200,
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


# --------------- P3(ii) padding-contribution ---------------


def p3b_padding_contribution_check(
    padded_samples_per_tissue: dict[
        str,
        Sequence[tuple[FloatArray, int, int, float]],
    ],
    ratio_threshold: float = 0.05,
    boundary_bins_override: int | None = None,
) -> CheckOutcome:
    """Audit pad-value induced F_1 leakage across a sample of truncated variants.

    Per ``docs/v2.1_04 §1 P3 acceptance criterion (ii)``: for each sampled
    truncated variant, recompute F_1 from the all-pad synthetic signal and
    compare to the real padded F_1.  Synthetic / real must be <= 0.05;
    otherwise the chosen pad value is doing biological work it shouldn't.

    The caller is responsible for the 5% sampling specified in v2.1 §5 #6;
    this function audits whatever samples it receives.

    Parameters
    ----------
    padded_samples_per_tissue:
        ``{tissue: [(real_signal, pad_left_bins, pad_right_bins, pad_value), ...]}``
        Only truncated variants belong here (caller filters by
        ``coverage_frac < 1.0``).
    ratio_threshold:
        Spec value 0.05 from v2.1 §1 P3(ii).
    boundary_bins_override:
        Forwarded to ``padding_contribution_check`` so the same boundary mask
        widening is applied to the synthetic.
    """
    if not padded_samples_per_tissue:
        return CheckOutcome(
            name="P3b_padding_contribution",
            status="N/A",
            details={"reason": "no truncated variants supplied"},
        )

    per_tissue: dict[str, dict[str, object]] = {}
    any_fail = False
    for tissue, samples in padded_samples_per_tissue.items():
        if not samples:
            per_tissue[tissue] = {
                "n_samples": 0,
                "n_fail": 0,
                "fail_fraction": 0.0,
            }
            continue
        n_fail = 0
        ratios: list[float] = []
        for real_signal, pad_left, pad_right, pad_value in samples:
            result = padding_contribution_check(
                real_signal=real_signal,
                pad_left_bins=pad_left,
                pad_right_bins=pad_right,
                pad_value=pad_value,
                boundary_bins_override=boundary_bins_override,
            )
            ratios.append(result["ratio"])
            if result["ratio"] > ratio_threshold:
                n_fail += 1
        fail_fraction = n_fail / len(samples)
        per_tissue[tissue] = {
            "n_samples": len(samples),
            "n_fail": n_fail,
            "fail_fraction": fail_fraction,
            "ratio_mean": float(np.mean(ratios)),
            "ratio_max": float(np.max(ratios)),
        }
        # v2.1 §1 P3(ii): any failure means the chrom-baseline must be
        # re-derived; we flag the run as a whole.
        if n_fail > 0:
            any_fail = True

    status: CheckStatus = "PASS" if not any_fail else "FAIL"
    return CheckOutcome(
        name="P3b_padding_contribution",
        status=status,
        details={"per_tissue": per_tissue, "ratio_threshold": ratio_threshold},
    )


# --------------- Sanity #6: boundary-handling audit ---------------


def p6_boundary_audit(
    boundary_audit_df: pl.DataFrame | None,
    output_dir: Path = BOUNDARY_AUDIT_DIR,
    timestamp_tag: str | None = None,
) -> CheckOutcome:
    """Write per-truncated-variant boundary metadata to a manifest parquet.

    Per ``docs/v2.1_04 §5`` check #6: every variant with ``coverage_frac < 1.0``
    must be logged with its ``pad_strategy``, ``pad_baseline``,
    ``pad_left_bins``, ``pad_right_bins``.  The check is a *logging* gate, not
    a numerical PASS/FAIL — but if truncated variants exist and no audit log
    was produced, that's a failure.

    Parameters
    ----------
    boundary_audit_df:
        Polars DataFrame with one row per truncated variant.  Expected
        columns: ``variant_id``, ``tissue``, ``coverage_frac``,
        ``pad_strategy``, ``pad_baseline``, ``pad_left_bins``,
        ``pad_right_bins``.  Caller is responsible for filtering down to
        truncated rows.  If ``None`` or empty, status is N/A (no truncated
        variants in the run).
    output_dir:
        Where to write the audit parquet.  Created if missing.
    timestamp_tag:
        Suffix on the filename for traceability.  Auto-generated to UTC
        ``YYYYMMDDTHHMMSSZ`` if not supplied.
    """
    from datetime import UTC, datetime

    if boundary_audit_df is None or boundary_audit_df.height == 0:
        return CheckOutcome(
            name="P6_boundary_audit",
            status="N/A",
            details={"reason": "no truncated variants in this run"},
        )

    if timestamp_tag is None:
        timestamp_tag = datetime.now(tz=UTC).strftime("%Y%m%dT%H%M%SZ")
    output_dir.mkdir(parents=True, exist_ok=True)
    audit_path = output_dir / f"boundary_audit_{timestamp_tag}.parquet"
    boundary_audit_df.write_parquet(audit_path, compression="zstd")

    # Per-tissue truncation count for the manifest line.
    per_tissue_counts: dict[str, int] = {}
    if "tissue" in boundary_audit_df.columns:
        for row in boundary_audit_df.group_by("tissue").len().iter_rows(named=True):
            per_tissue_counts[str(row["tissue"])] = int(row["len"])

    return CheckOutcome(
        name="P6_boundary_audit",
        status="PASS",
        details={
            "audit_path": str(audit_path),
            "n_truncated_variants": int(boundary_audit_df.height),
            "per_tissue_truncated_counts": per_tissue_counts,
        },
    )


# --------------- G1-G4: graph sanity gates (ResearcherC L4) ---------------


def g1_graph_available(graph: object | None) -> CheckOutcome:
    """PASS iff a non-empty E-P contact graph is supplied."""
    if graph is None:
        return CheckOutcome(
            name="G1_graph_available",
            status="N/A",
            details={"reason": "no graph supplied (L4 disabled or no Hi-C data)"},
        )
    n_nodes = int(getattr(graph, "n_nodes", 0))
    adjacency = getattr(graph, "adjacency", None)
    n_edges = int(getattr(adjacency, "nnz", 0))
    status: CheckStatus = "PASS" if n_nodes > 0 and n_edges > 0 else "FAIL"
    return CheckOutcome(
        name="G1_graph_available",
        status=status,
        details={"n_nodes": n_nodes, "n_edges": n_edges},
    )


def g2_laplacian_valid(graph: object | None, eps: float = 1e-8) -> CheckOutcome:
    """PASS iff the combinatorial Laplacian is symmetric (within eps) and PSD."""
    if graph is None or not hasattr(graph, "adjacency"):
        return CheckOutcome(
            name="G2_laplacian_valid",
            status="N/A",
            details={"reason": "no graph supplied"},
        )
    try:
        from epispectra.graph.laplacian import EpGraph, combinatorial_laplacian
    except ImportError as exc:  # pragma: no cover
        return CheckOutcome(
            name="G2_laplacian_valid",
            status="FAIL",
            details={"reason": f"laplacian module unavailable: {exc}"},
        )

    if not isinstance(graph, EpGraph):
        return CheckOutcome(
            name="G2_laplacian_valid",
            status="FAIL",
            details={
                "reason": f"graph must be EpGraph, got {type(graph).__name__}",
            },
        )
        
    L = combinatorial_laplacian(graph)
    # Symmetric check on the sparse object.
    sym_err = float(abs(L - L.T).max()) if hasattr(L, "T") else float("inf")
    # PSD check via the smallest eigenvalue (Lanczos) — fall back to a
    # dense-ish toy check if the graph is small enough.
    n = int(getattr(graph, "n_nodes", 0))
    lam_min: float
    if n <= 64:
        import scipy.sparse as sp

        lam_min = float(np.linalg.eigvalsh(sp.csr_matrix(L).toarray()).min())
    else:
        import scipy.sparse.linalg as spla

        try:
            lam_min = float(spla.eigsh(L, k=1, which="SA", return_eigenvectors=False)[0])
        except Exception as exc:  # pragma: no cover  (large-graph fallback)
            return CheckOutcome(
                name="G2_laplacian_valid",
                status="FAIL",
                details={"reason": f"Lanczos failed: {exc}", "sym_err": sym_err},
            )
    symmetric = sym_err <= eps
    psd = lam_min >= -eps
    status: CheckStatus = "PASS" if (symmetric and psd) else "FAIL"
    return CheckOutcome(
        name="G2_laplacian_valid",
        status=status,
        details={
            "sym_err": sym_err,
            "lambda_min": lam_min,
            "eps": eps,
            "symmetric": symmetric,
            "psd": psd,
        },
    )


def g3_heat_features_finite(
    graph_features_sample: dict[str, float] | None,
) -> CheckOutcome:
    """PASS iff every graph__* + heat__* feature in the sample is finite.

    The caller supplies a representative single-variant feature dict; this
    is a cheap audit gate (one variant) rather than a full-matrix scan.
    """
    if not graph_features_sample:
        return CheckOutcome(
            name="G3_heat_features_finite",
            status="N/A",
            details={"reason": "no graph_features sample supplied"},
        )
    bad_keys: list[str] = []
    for k, v in graph_features_sample.items():
        if not np.isfinite(v):
            bad_keys.append(k)
    status: CheckStatus = "PASS" if not bad_keys else "FAIL"
    return CheckOutcome(
        name="G3_heat_features_finite",
        status=status,
        details={
            "n_keys_checked": len(graph_features_sample),
            "non_finite_keys": bad_keys,
        },
    )


def g4_variant_node_coverage(
    coverage: float | None,
    min_frac: float = 0.80,
) -> CheckOutcome:
    """PASS iff at least ``min_frac`` of variants map into the graph node set."""
    if coverage is None:
        return CheckOutcome(
            name="G4_variant_node_coverage",
            status="N/A",
            details={"reason": "no graph supplied; cannot measure coverage"},
        )
    status: CheckStatus = "PASS" if coverage >= min_frac else "FAIL"
    return CheckOutcome(
        name="G4_variant_node_coverage",
        status=status,
        details={"coverage": float(coverage), "min_frac": min_frac},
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
    ld_matrix: FloatArray | None = None,
    ld_n_ref: int | None = None,
    ld_panel_label: str = "unknown",
    ld_ancestry_match: bool = False,
    signals_per_tissue: dict[str, Sequence[FloatArray]] | None = None,
    standardizer: PerModalityStandardizer | None = None,
    standardizer_fit_fold_id_expected: int | None = None,
    manuscript_path: Path | None = None,
    padded_samples_per_tissue: dict[str, Sequence[tuple[FloatArray, int, int, float]]]
    | None = None,
    boundary_audit_df: pl.DataFrame | None = None,
    graph: object | None = None,
    variant_node_coverage: float | None = None,
    graph_features_sample: dict[str, float] | None = None,
    g4_min_coverage_frac: float = 0.80,
    p3_n_permutations: int = 200,
) -> SanityReport:
    """Run the P1-P5 + v2.1 P3(ii) + v2.1 #6 sanity battery.

    The v2.1 additions (``padded_samples_per_tissue``, ``boundary_audit_df``)
    default to ``None`` so existing M1 / M2 callers continue to PASS through
    the new gates as N/A.  Callers that have a feature parquet with truncated
    variants are responsible for filtering down to ``coverage_frac < 1.0``
    rows and (per v2.1 §5 #6) drawing a 5% sample for P3(ii).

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

    outcomes.append(
        p3_dft_perm_check(signals_per_tissue or {}, n_permutations=p3_n_permutations),
    )

    outcomes.append(
        p3b_padding_contribution_check(padded_samples_per_tissue or {}),
    )

    outcomes.append(p4_no_p_as_significance(manuscript_path))

    outcomes.append(
        p5_standardization_check(
            standardizer=standardizer,
            fit_fold_id_expected=standardizer_fit_fold_id_expected,
        )
    )

    outcomes.append(p6_boundary_audit(boundary_audit_df))

    # ResearcherC G1-G4 — graph-layer sanity gates.
    outcomes.append(g1_graph_available(graph))
    outcomes.append(g2_laplacian_valid(graph))
    outcomes.append(g3_heat_features_finite(graph_features_sample))
    outcomes.append(g4_variant_node_coverage(variant_node_coverage, g4_min_coverage_frac))

    report = SanityReport(outcomes=tuple(outcomes))
    _LOG.info(
        "Sanity P1-P6 + G1-G4: %s",
        ", ".join(f"{o.name}={o.status}" for o in outcomes),
    )
    return report
