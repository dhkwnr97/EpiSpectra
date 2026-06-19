"""Assemble every ``run_all_sanity`` kwarg from M2 + M3 artifacts.

This module is the connective tissue between the feature parquet / signal
cache / SuSiE-RSS fine-mapping fits parquet / E-P graph artifact, and the sanity
suite.  The producers here read those artifacts and emit a single
``SanityInputs`` container that the training pipeline + standalone sanity
script both consume identically.

Two callers:

* ``scripts/train_full_pipeline.py`` builds inputs from the real M2 outputs.
* ``tests/test_full_v21_sanity_suite.py`` uses
  ``build_sanity_inputs_synthetic`` to assemble well-behaved inputs from
  thin air, so the smoke harness can assert "no N/A, no FAIL" without
  needing real BigWigs / R / LD matrices.

N/A semantics: a missing artifact (no signal cache, no fine-mapping fits, no
graph) produces ``None`` in the corresponding field.  Downstream the
sanity check then returns N/A, with the run_log payload making the cause
auditable (``finemap_fits_path: null`` etc.).  This matches
``docs/ResearcherC.txt`` "Log every N/A reason explicitly".
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import polars as pl

from epispectra.spectral.signal_cache import iter_cached_variants, load_signal
from epispectra.util.logging import get_logger
from epispectra.util.paths import SIGNAL_CACHE_ROOT

_LOG = get_logger(__name__)

FloatArray = npt.NDArray[np.float64]


@dataclass(frozen=True)
class SanityInputs:
    """Container for every kwarg ``run_all_sanity`` understands."""

    signals_per_tissue: dict[str, list[FloatArray]]
    padded_samples_per_tissue: dict[str, list[tuple[FloatArray, int, int, float]]]
    boundary_audit_df: pl.DataFrame | None
    ld_matrix: FloatArray | None
    ld_n_ref: int | None
    ld_panel_label: str
    ld_ancestry_match: bool
    manuscript_path: Path | None
    # ResearcherC G1-G4 inputs.
    graph: Any | None = None
    variant_node_coverage: float | None = None
    graph_features_sample: dict[str, float] | None = None
    # Provenance counts for the run_log payload.
    provenance: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Boundary-audit DataFrame construction
# ---------------------------------------------------------------------------

_BOUNDARY_AUDIT_COLUMNS: tuple[str, ...] = (
    "variant_id",
    "tissue",
    "coverage_frac",
    "pad_strategy",
    "pad_baseline",
    "pad_left_bins",
    "pad_right_bins",
)


def _first_existing_col(
    columns: set[str],
    candidates: tuple[str, ...],
) -> str | None:
    """Return the first candidate column present in a feature dataframe."""
    for col in candidates:
        if col in columns:
            return col
    return None


def _truncated_boundary_audit(
    features_df: pl.DataFrame,
    bigwig_modality: str,
) -> pl.DataFrame | None:
    """Filter a features parquet to truncated variants and rename to the
    v2.1 §5 #6 audit schema.

    Returns ``None`` if the modality-specific boundary columns are missing
    (typically because ``--skip-dft`` was used at feature-compute time).
    """
    cov_col = f"dft_{bigwig_modality}__boundary_coverage_frac"
    if cov_col not in features_df.columns:
        return None
    base = features_df.filter(pl.col(cov_col) < 1.0)
    if base.height == 0:
        return None

    pad_strategy_col = f"pad_strategy_{bigwig_modality}"
    return base.select(
        pl.col("variant_id"),
        pl.col("tissue"),
        pl.col(cov_col).alias("coverage_frac"),
        (pl.col(pad_strategy_col) if pad_strategy_col in base.columns else pl.lit("unknown")).alias(
            "pad_strategy"
        ),
        pl.col(f"dft_{bigwig_modality}__boundary_pad_baseline").alias("pad_baseline"),
        pl.col(f"dft_{bigwig_modality}__boundary_pad_left_bins").alias("pad_left_bins"),
        pl.col(f"dft_{bigwig_modality}__boundary_pad_right_bins").alias("pad_right_bins"),
    )


def _sample_truncated_for_p3b(
    boundary_audit_df: pl.DataFrame,
    signal_cache_root: Path,
    bigwig_modality: str,
    padding_audit_frac: float,
    seed: int,
) -> dict[str, list[tuple[FloatArray, int, int, float]]]:
    """For each tissue, reservoir-sample ``padding_audit_frac`` of truncated
    variants (min 1), reload their signals, and build the P3b tuples.
    """
    out: dict[str, list[tuple[FloatArray, int, int, float]]] = {}
    if boundary_audit_df.height == 0:
        return out
    for tissue in boundary_audit_df["tissue"].unique().to_list():
        sub = boundary_audit_df.filter(pl.col("tissue") == tissue)
        n_pick = max(1, int(round(sub.height * padding_audit_frac)))
        sample = sub.sample(n=min(n_pick, sub.height), seed=seed)
        tuples: list[tuple[FloatArray, int, int, float]] = []
        for row in sample.iter_rows(named=True):
            sig = load_signal(
                tissue=row["tissue"],
                modality=bigwig_modality,
                variant_id=row["variant_id"],
                root=signal_cache_root,
            )
            if sig is None:
                continue
            tuples.append(
                (
                    np.asarray(sig, dtype=np.float64),
                    int(row["pad_left_bins"]),
                    int(row["pad_right_bins"]),
                    float(row["pad_baseline"]),
                )
            )
        if tuples:
            out[tissue] = tuples
    return out


# ---------------------------------------------------------------------------
# Public builders
# ---------------------------------------------------------------------------


def build_sanity_inputs_from_train(
    train_df: pl.DataFrame,
    bigwig_modality: str,
    signal_cache_root: Path = SIGNAL_CACHE_ROOT,
    finemap_fits_path: Path | None = None,
    graph: Any | None = None,
    manuscript_path: Path | None = None,
    padding_audit_frac: float = 0.05,
    max_signals_per_tissue: int = 200,
    ancestry: str = "EUR",
    seed: int = 42,
) -> SanityInputs:
    """Assemble sanity inputs from real M2/M3 artifacts.

    Missing artifacts produce ``None`` fields; downstream checks report N/A
    with the provenance dict explaining why.
    """
    signals_per_tissue: dict[str, list[FloatArray]] = {}
    for tissue in train_df["tissue"].unique().to_list():
        loaded: list[FloatArray] = []
        for variant_id, _ in iter_cached_variants(
            tissue=tissue,
            modality=bigwig_modality,
            root=signal_cache_root,
        ):
            if len(loaded) >= max_signals_per_tissue:
                break
            sig = load_signal(
                tissue=tissue,
                modality=bigwig_modality,
                variant_id=variant_id,
                root=signal_cache_root,
            )
            if sig is not None:
                loaded.append(np.asarray(sig, dtype=np.float64))
        if loaded:
            signals_per_tissue[tissue] = loaded

    boundary_audit_df = _truncated_boundary_audit(train_df, bigwig_modality)
    if boundary_audit_df is not None and boundary_audit_df.height > 0:
        padded_samples_per_tissue = _sample_truncated_for_p3b(
            boundary_audit_df=boundary_audit_df,
            signal_cache_root=signal_cache_root,
            bigwig_modality=bigwig_modality,
            padding_audit_frac=padding_audit_frac,
            seed=seed,
        )
    else:
        padded_samples_per_tissue = {}

    # SuSiE-RSS LD-matrix audit (optional).
    ld_matrix: FloatArray | None = None
    ld_n_ref: int | None = None
    ld_panel_label = "unknown"
    ld_ancestry_match = False
    if finemap_fits_path is not None and finemap_fits_path.exists():
        try:
            from epispectra.finemap.io import load_largest_ld_matrix

            picked = load_largest_ld_matrix(finemap_fits_path)
        except ImportError:
            picked = None
        if picked is not None:
            ld_matrix, ld_n_ref, ld_panel_label = picked
            ld_ancestry_match = ancestry.upper() == "EUR" and "EUR" in ld_panel_label.upper()

    # E-P graph audit (optional).  The caller may pass a pre-built EpGraph
    # (training pipeline builds it once during M2 anyway).  When None, G1-G4
    # all N/A — defensible per ResearcherC.
    variant_node_coverage: float | None = None
    if graph is not None:
        variant_node_coverage = _measure_variant_node_coverage(graph, train_df)

    # Representative graph_features sample for G3 (finite-output check).
    graph_features_sample: dict[str, float] | None = None
    graph_cols = [c for c in train_df.columns if c.startswith("graph__")]
    if graph_cols:
        first = train_df.head(1).to_dicts()[0]
        graph_features_sample = {c: float(first[c]) for c in graph_cols if first.get(c) is not None}

    provenance = {
        "n_signals_per_tissue": {t: len(s) for t, s in signals_per_tissue.items()},
        "n_truncated_audited_per_tissue": {t: len(s) for t, s in padded_samples_per_tissue.items()},
        "finemap_fits_path": str(finemap_fits_path) if finemap_fits_path else None,
        "graph_supplied": graph is not None,
        "manuscript_path": str(manuscript_path) if manuscript_path else None,
        "signal_cache_root": str(signal_cache_root),
        "bigwig_modality": bigwig_modality,
        "ancestry": ancestry,
    }

    return SanityInputs(
        signals_per_tissue=signals_per_tissue,
        padded_samples_per_tissue=padded_samples_per_tissue,
        boundary_audit_df=boundary_audit_df,
        ld_matrix=ld_matrix,
        ld_n_ref=ld_n_ref,
        ld_panel_label=ld_panel_label,
        ld_ancestry_match=ld_ancestry_match,
        manuscript_path=manuscript_path,
        graph=graph,
        variant_node_coverage=variant_node_coverage,
        graph_features_sample=graph_features_sample,
        provenance=provenance,
    )


def _measure_variant_node_coverage(
    graph: Any,
    train_df: pl.DataFrame,
) -> float:
    """Fraction of training variants whose nearest bin is in ``graph.node_ids``."""
    node_id_set = set(graph.node_ids)
    n_total = train_df.height
    if n_total == 0:
        return 0.0
    resolution_bp = int(getattr(graph, "resolution_bp", 10_000))
    n_in_graph = 0
    if "chromosome" not in train_df.columns or "position" not in train_df.columns:
        return 0.0
    for row in train_df.iter_rows(named=True):
        chrom = str(row.get("chromosome"))
        pos = int(row.get("position", 0))
        bin_start = (pos // resolution_bp) * resolution_bp
        if f"{chrom}:{bin_start}" in node_id_set:
            n_in_graph += 1
    return n_in_graph / n_total


# ---------------------------------------------------------------------------
# Synthetic builder for the smoke harness
# ---------------------------------------------------------------------------


def build_sanity_inputs_synthetic(
    seed: int = 42,
    n_variants_per_tissue: int = 24,
    n_tissues: int = 2,
    n_truncated: int = 3,
) -> SanityInputs:
    """Deterministic, well-behaved inputs that drive every check to PASS.

    Used by ``tests/test_full_v21_sanity_suite.py`` + the smoke harness.
    No BigWigs, no R, no real LD panels touched.
    """
    rng = np.random.default_rng(seed)
    n_bins = 1000

    def _biology_signal(seed_offset: int) -> FloatArray:
        """Synthetic signal with deliberate *high-frequency* structure.

        F_1 (the permutation test target) sums power for k > k* = N/4 = 250.
        We inject strong k=300, k=400 sines so the observed F_1 substantially
        exceeds the permuted-baseline F_1; otherwise P3 would correctly
        report DROP_F1 on this flat synthetic data.  The added low-freq
        component keeps the signal biology-shaped (real ATAC has both).
        """
        local = np.random.default_rng(seed + seed_offset)
        t = np.linspace(0.0, 1.0, n_bins)
        return (
            0.3
            + 0.2 * np.sin(2 * np.pi * 5 * t)
            + 0.5 * np.sin(2 * np.pi * 300 * t)
            + 0.5 * np.sin(2 * np.pi * 400 * t)
            + 0.02 * local.standard_normal(n_bins)
        ).astype(np.float64)

    tissues = [f"tissue_{i}" for i in range(n_tissues)]
    signals_per_tissue: dict[str, list[FloatArray]] = {
        t: [_biology_signal(i * n_variants_per_tissue + j) for j in range(n_variants_per_tissue)]
        for i, t in enumerate(tissues)
    }

    # P3b padded samples: take the last N_truncated signals per tissue,
    # synthetically pad a slab on the right at the in-bounds mean.
    padded_samples_per_tissue: dict[str, list[tuple[FloatArray, int, int, float]]] = {}
    boundary_rows: list[dict[str, Any]] = []
    for tissue in tissues:
        rows: list[tuple[FloatArray, int, int, float]] = []
        for j, sig in enumerate(signals_per_tissue[tissue][-n_truncated:]):
            pad_right = 100
            inbounds = sig[:-pad_right]
            pad_value = float(inbounds.mean())
            padded = np.concatenate([inbounds, np.full(pad_right, pad_value)])
            rows.append((padded, 0, pad_right, pad_value))
            boundary_rows.append(
                {
                    "variant_id": f"syn_{tissue}_{j}",
                    "tissue": tissue,
                    "coverage_frac": 0.9,
                    "pad_strategy": "chrom_baseline",
                    "pad_baseline": pad_value,
                    "pad_left_bins": 0,
                    "pad_right_bins": pad_right,
                }
            )
        padded_samples_per_tissue[tissue] = rows

    boundary_audit_df = pl.DataFrame(boundary_rows) if boundary_rows else None

    # A 4-by-4 well-conditioned LD matrix (correlation matrix with off-diagonals
    # small enough to keep condition number low).
    base = rng.standard_normal((200, 4))
    ld_matrix = np.corrcoef(base, rowvar=False)
    ld_n_ref = 200

    return SanityInputs(
        signals_per_tissue=signals_per_tissue,
        padded_samples_per_tissue=padded_samples_per_tissue,
        boundary_audit_df=boundary_audit_df,
        ld_matrix=ld_matrix,
        ld_n_ref=ld_n_ref,
        ld_panel_label="UKBB_EUR_synth",
        ld_ancestry_match=True,
        manuscript_path=None,  # smoke harness writes its own SHAP-style markdown
        graph=_synthetic_graph(),
        variant_node_coverage=1.0,
        graph_features_sample={
            "graph__heat_kernel_energy": 0.5,
            "graph__dirichlet_energy": 0.3,
            "graph__local_degree": 4.0,
            "graph__local_clustering": 0.25,
        },
        provenance={"source": "synthetic", "seed": seed},
    )


def _synthetic_graph() -> Any:
    """Build a tiny, well-formed EpGraph (4-node ring) for G1-G4."""
    import scipy.sparse as sp

    from epispectra.graph.laplacian import EpGraph

    n = 4
    row = np.array([0, 1, 1, 2, 2, 3, 3, 0])
    col = np.array([1, 0, 2, 1, 3, 2, 0, 3])
    data = np.ones(row.size, dtype=np.float64)
    adj = sp.csr_matrix((data, (row, col)), shape=(n, n))
    return EpGraph(
        node_ids=tuple(f"chr1:{i * 10_000}" for i in range(n)),
        adjacency=adj,
        tissue="synthetic",
        resolution_bp=10_000,
    )
