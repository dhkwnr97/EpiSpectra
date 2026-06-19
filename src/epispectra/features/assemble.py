"""Assemble the L5 input feature vector (v0.3.3).

Per `docs/v3_05 §2.5`, with the v0.3.3 AlphaGenome change:

    Feature vector = [ AlphaGenome Tier S (~3–20)  |  finemap (11)  |  GPW (28)
                     |  AGW (≤68)  |  DFT (8)  |  heat (5) ]
    Total ≈ 100–200 dims (vs ~5120 in v0.3.2).

v0.3.3 AlphaGenome change (replaces the raw-flatten ``_ag_columns`` 5000-col
block): the AlphaGenome contribution is now the **Tier S** scorer block — one
``raw_score`` (+ GnomAD-background ``quantile_score``) per tissue-filtered track,
produced by ``score_variant`` and cached in ``alphagenome/scores_cache.py``.
The column set is fixed by a per-tissue schema manifest (``tier_s_schema``), so
the schema-stability invariant (cheap vertical shard merge) is preserved.
AGW (L2b) still consumes the raw δ_m Zarr cache and is unchanged.

v0.3.2 schema (unchanged here):
* GPW: 28 cols. Depth clamped at pywt.dwt_max_level(512, 8) = 6.
* AGW: 17 cols per modality (68 total). Depth clamped at
       pywt.dwt_max_level(1024, 8) = 7.
See `docs/known_caveats.md §depth_clamp`.

This module emits a single-row Polars DataFrame per (variant, tissue), with
columns named consistently so the L5 LightGBM model receives a stable schema.

Column naming conventions (used by `features/standardize.py` for modality
detection and by `ablation/configs.py` for lens-mask drops):

| Prefix              | Lens                            | Standardized in M3? |
|---------------------|---------------------------------|---------------------|
| `ag__<modality>__…__raw`      | AlphaGenome Tier S (L2a) | yes — train fold only (P5) |
| `ag__<modality>__…__quantile` | AlphaGenome Tier S (L2a) | no — already scale-invariant |
| `dft_<modality>__`  | Fourier (L3)                    | no                  |
| `graph__`           | Heat kernel (L4)                | no                  |
| `finemap__`         | SuSiE-RSS fine-mapping (L1a)    | no                  |
| `gpw__`             | GWAS-Posterior Wavelet (L1b)    | no                  |
| `agw__<modality>__` | AlphaGenome Variant-Effect Wavelet (L2b) | no         |
"""

from __future__ import annotations

import polars as pl

from epispectra.finemap.schema import FineMapResult
from epispectra.wavelet import (
    AGW_FEATURE_KEYS_PER_MODALITY,
    AGW_MODALITIES,
    GPW_FEATURE_KEYS,
    agw_nan_block,
    gpw_nan_block,
)

# Fixed graph-feature key set — `_graph_columns` always emits exactly these
# four columns (zero-filled when the upstream `graph_features` dict is
# missing keys, e.g. when --skip-graph or variant_node not in graph).
_EXPECTED_GRAPH_KEYS: tuple[str, ...] = (
    "dirichlet_energy",
    "smoothed_2hop",
    "smoothed_3hop",
    "local_clustering_coef",
)


# ResearcherC §L5 enrichment-feature scaffolding.  Loaders are deferred to
# the next phase; for v2.1 we ensure the feature matrix HAS these columns
# (NaN-filled), so ResearcherC §G.1 acceptance ("feature matrix contains
# these feature blocks") is satisfied schema-wise.  A top-level
# `enrichment_provenance` column records the status, satisfying §F
# ("Log every N/A reason explicitly").
CHROMHMM_COLUMNS: tuple[str, ...] = (
    "chromhmm__state_id",
    "chromhmm__is_promoter",
    "chromhmm__is_enhancer",
    "chromhmm__is_repressed",
    "chromhmm__is_quiescent",
)

REGULATORY_COLUMNS: tuple[str, ...] = (
    "regulatory__overlaps_enhancer",
    "regulatory__overlaps_promoter",
    "regulatory__overlaps_ctcf",
    "regulatory__overlaps_ccre",
    "regulatory__distance_to_tss",
    "regulatory__distance_to_nearest_enhancer",
)

CONSERVATION_COLUMNS: tuple[str, ...] = (
    "conservation__phylop_at_variant",
    "conservation__phylop_mean_100bp",
    "conservation__phylop_max_100bp",
    "conservation__phastcons_at_variant",
    "conservation__phastcons_mean_100bp",
    "conservation__phastcons_max_100bp",
)


def _enrichment_columns_nan_block() -> dict[str, float]:
    """All ChromHMM / regulatory / conservation columns NaN-filled.

    LightGBM (4.5+) handles NaN natively in split decisions, so this is the
    biology-honest default ("data not loaded") rather than a silent zero
    that the model could mistake for a real feature value.
    """
    out: dict[str, float] = {}
    for col in CHROMHMM_COLUMNS + REGULATORY_COLUMNS + CONSERVATION_COLUMNS:
        out[col] = float("nan")
    return out


def _ag_tier_s_columns(
    ag_scores: pl.DataFrame | None,
    tier_s_schema: list[str],
) -> dict[str, float]:
    r"""Pivot the tidy Tier S score frame onto the fixed ``tier_s_schema``.

    Each cached score row carries a ``col_base`` (e.g.
    ``ag__atac__<track>__center501``) plus ``raw_score`` and ``quantile_score``.
    We expand those into ``<col_base>__raw`` / ``<col_base>__quantile`` columns
    and project onto the per-tissue ``tier_s_schema`` so every variant emits the
    *same* column set (NaN-filling any track missing for this variant).

    NaN (not zero) marks an unavailable score: a real ``raw_score == 0`` (no
    predicted effect) is biologically distinct from "track not scored here".
    LightGBM 4.5+ routes NaN natively; the standardizer's polars mean/std skip
    NaN when fitting on the train fold.  Quantile columns are passed through
    verbatim (already scale-invariant — see ``features/standardize.py``).
    """
    lookup: dict[str, float] = {}
    if ag_scores is not None and ag_scores.height > 0 and "col_base" in ag_scores.columns:
        has_raw = "raw_score" in ag_scores.columns
        has_q = "quantile_score" in ag_scores.columns
        for rec in ag_scores.iter_rows(named=True):
            base = str(rec["col_base"])
            raw = rec["raw_score"] if has_raw else None
            quant = rec["quantile_score"] if has_q else None
            lookup[f"{base}__raw"] = float("nan") if raw is None else float(raw)
            lookup[f"{base}__quantile"] = float("nan") if quant is None else float(quant)
    return {col: lookup.get(col, float("nan")) for col in tier_s_schema}


def _dft_columns(modality: str, dft_features: dict[str, float]) -> dict[str, float]:
    """DFT features renamed to include the modality (e.g. `dft_atac__F_1`)."""
    out: dict[str, float] = {}
    for k, v in dft_features.items():
        # Only export F_1..F_8 + k_star + f_bar; drop any extras.
        if k.startswith("F_") or k in ("k_star", "f_bar"):
            out[f"dft_{modality}__{k}"] = float(v)
    return out


def _dft_boundary_columns(
    modality: str,
    boundary_features: dict[str, float],
) -> dict[str, float]:
    """Boundary metadata for chromosome-end DFT windows (v2.1 §4.1: B1..B7).

    The numerical feature ``pad_baseline`` (B7) joins the existing six fields
    per v2.1.  The companion ``pad_strategy`` (categorical) is *not* emitted
    here — it is stored as a top-level row column ``pad_strategy_<modality>``
    by the caller for reproducibility but is not a model input.
    """
    allowed = {
        "truncated_left",
        "truncated_right",
        "coverage_frac",
        "pad_left_bins",
        "pad_right_bins",
        "dist_telomere_bp",
        "pad_baseline",
    }
    return {
        f"dft_{modality}__boundary_{k}": float(v)
        for k, v in boundary_features.items()
        if k in allowed
    }


def _graph_columns(graph_features: dict[str, float]) -> dict[str, float]:
    """Always emit the four expected graph features.

    Fixed schema (per Step 5f): downstream parquet merging relies on every row
    having the same column set, regardless of whether the variant was inside
    the Hi-C graph or --skip-graph was passed.

    Missing-key policy: **NaN-fill**, not zero-fill.  A variant whose locus
    bin is absent from the E-P graph (or for which the graph lens was not
    computed at all) has *undefined* graph features — labelling them as 0
    would silently impersonate a legitimate "graph signal computed and was
    flat" measurement and bias the model.  Present keys are passed through
    as floats (so even an explicit ``{k: 0.0}`` from
    `compute_graph_features` is preserved as 0.0 — a true computed zero is
    distinct from the unavailable case).
    """
    return {
        f"graph__{k}": (float(graph_features[k]) if k in graph_features else float("nan"))
        for k in _EXPECTED_GRAPH_KEYS
    }


_FINEMAP_NAN_COLUMNS: tuple[str, ...] = (
    "finemap__pip",
    "finemap__posterior_beta",
    "finemap__cs_id",
    "finemap__cs_size",
    "finemap__n_credible_sets",
    "finemap__kappa",
)


def _finemap_columns(finemap_result: FineMapResult | None, variant_id: str) -> dict[str, float]:
    """Pull the SuSiE-RSS L1a features for ``variant_id`` out of the locus fit.

    Missing-data policy (NaN, not zero): when ``finemap_result`` is ``None`` or
    the variant is absent from the locus, all 6 columns are NaN. Reason: a
    real ``pip == 0`` (variant present but excluded by SuSiE) is biologically
    distinct from "no fine-mapping done here". LightGBM 4.5.x routes NaN
    natively in split decisions, preserving the distinction.
    """
    if finemap_result is None:
        return {col: float("nan") for col in _FINEMAP_NAN_COLUMNS}
    try:
        idx = finemap_result.variant_ids.index(variant_id)
        pip = float(finemap_result.pip[idx])
        posterior_beta = float(finemap_result.posterior_beta[idx])
        cs_id = int(finemap_result.cs_id[idx])
        cs_size = int(finemap_result.cs_size[idx])
    except ValueError:
        return {col: float("nan") for col in _FINEMAP_NAN_COLUMNS}

    return {
        "finemap__pip": pip,
        "finemap__posterior_beta": posterior_beta,
        "finemap__cs_id": float(cs_id),
        "finemap__cs_size": float(cs_size),
        "finemap__n_credible_sets": float(finemap_result.n_credible_sets),
        "finemap__kappa": float(finemap_result.kappa),
    }


def _gpw_columns(gpw_features: dict[str, float] | None) -> dict[str, float]:
    """Always emit the 28 GPW feature columns (v0.3.2; 16 locus + 12 variant).

    Fixed schema (matches ``epispectra.wavelet.gpw.GPW_FEATURE_KEYS``). When
    ``gpw_features`` is ``None`` (variant not in the GPW table, or its locus
    was below the P < 30 gate), all 28 columns are NaN-filled — matching the
    biological-honesty policy used elsewhere in this module.
    """
    if gpw_features is None:
        return gpw_nan_block()
    out: dict[str, float] = {}
    for key in GPW_FEATURE_KEYS:
        value = gpw_features.get(key)
        out[key] = float("nan") if value is None else float(value)
    return out


def _agw_columns(
    agw_features: dict[str, float] | None,
    available_modalities: tuple[str, ...] = AGW_MODALITIES,
) -> dict[str, float]:
    """Always emit the AGW feature columns (17 × 4 = 68 by default, v0.3.2).

    Fixed schema (matches ``epispectra.wavelet.agw.AGW_FEATURE_KEYS_PER_MODALITY``).
    When ``agw_features`` is ``None`` the full block is NaN-filled; when a
    modality column is missing it is NaN-filled.
    """
    if agw_features is None:
        return agw_nan_block(available_modalities)
    out: dict[str, float] = {}
    for modality in AGW_MODALITIES:
        for key in AGW_FEATURE_KEYS_PER_MODALITY[modality]:
            value = agw_features.get(key)
            out[key] = float("nan") if value is None else float(value)
    return out


def assemble_feature_dict(
    variant_id: str,
    tissue: str,
    ag_scores: pl.DataFrame | None,
    tier_s_schema: list[str],
    dft_per_modality: dict[str, dict[str, float]],
    graph_features: dict[str, float],
    finemap_result: FineMapResult | None,
    gpw_features: dict[str, float] | None = None,
    agw_features: dict[str, float] | None = None,
    available_agw_modalities: tuple[str, ...] = AGW_MODALITIES,
    dft_boundary_per_modality: dict[str, dict[str, float]] | None = None,
) -> dict[str, object]:
    """Build the row dict for one ``(variant, tissue)`` with a **fixed schema**.

    Unlike `assemble_feature_vector` (which returns a 1-row Polars DataFrame),
    this returns the plain Python dict directly.  Memory cost is ~10× lower
    than constructing a per-variant Polars DataFrame because there is no
    per-row Arrow schema, no column metadata, and no chunk header allocation.
    The intended caller is the streaming-shard variant loop in
    ``scripts/compute_features_for_all_variants.py`` (Step 5f).

    Fixed-schema guarantees (every returned dict has the same keys):

    * Always emits exactly the ``ag__*`` columns in ``tier_s_schema`` (the
      per-tissue Tier S manifest), NaN-filling any track not scored for this
      variant.  See `_ag_tier_s_columns`.
    * Always emits the four `_EXPECTED_GRAPH_KEYS` (NaN-filled when
      `--skip-graph` is set or `variant_node` is not in the graph).
    * Always emits the six ``finemap__*`` columns (NaN-filled when no locus fit
      or variant absent from the locus).
    * Always emits the 28 ``gpw__*`` columns (NaN-filled when no GPW row
      for this variant, or its locus was below the P < 30 gate).
    * Always emits the 17 × 4 = 68 ``agw__*`` columns (NaN-filled per modality).
    * DFT columns vary by ``dft_per_modality.keys()`` (caller's responsibility
      to make this consistent across all variants in a single run — typically
      one entry for the configured ``--bigwig-modality``).
    """
    row: dict[str, object] = {"variant_id": variant_id, "tissue": tissue}

    # AlphaGenome Tier S lens — fixed column set from the per-tissue manifest.
    row.update(_ag_tier_s_columns(ag_scores, tier_s_schema))

    # DFT lens — caller controls modality set (consistent across the run).
    for modality, features in dft_per_modality.items():
        row.update(_dft_columns(modality, features))

    if dft_boundary_per_modality is not None:
        for modality, features in dft_boundary_per_modality.items():
            row.update(_dft_boundary_columns(modality, features))

    # Graph lens — fixed 4 keys, NaN-filled by _graph_columns when missing.
    row.update(_graph_columns(graph_features))

    # L1a SuSiE-RSS — fixed 6 keys, NaN-filled when no fit / variant absent.
    row.update(_finemap_columns(finemap_result, variant_id))

    # L1b GPW — fixed 40 keys, NaN-filled when no locus posterior / below-gate.
    row.update(_gpw_columns(gpw_features))

    # L2b AGW — fixed 21 × |modalities| keys, NaN-filled per missing modality.
    row.update(_agw_columns(agw_features, available_agw_modalities))

    # ResearcherC §G.1 enrichment-block scaffolding (loaders deferred):
    # ChromHMM / regulatory / conservation columns appear in the matrix as
    # NaN until the per-tissue loaders are wired.  `enrichment_provenance`
    # tracks the reason so the run_log audit is explicit.
    row.update(_enrichment_columns_nan_block())
    row["enrichment_provenance"] = "missing_data"

    return row


def assemble_feature_vector(
    variant_id: str,
    tissue: str,
    ag_scores: pl.DataFrame | None,
    tier_s_schema: list[str],
    dft_per_modality: dict[str, dict[str, float]],
    graph_features: dict[str, float],
    finemap_result: FineMapResult | None,
    gpw_features: dict[str, float] | None = None,
    agw_features: dict[str, float] | None = None,
    available_agw_modalities: tuple[str, ...] = AGW_MODALITIES,
    dft_boundary_per_modality: dict[str, dict[str, float]] | None = None,
) -> pl.DataFrame:
    """Single-row feature DataFrame for one (variant, tissue).

    Thin wrapper around `assemble_feature_dict` for backward compatibility
    with tests and single-variant CLI calls.  Production multi-variant loops
    (Step 5f) should call `assemble_feature_dict` directly and batch dicts
    into Polars DataFrames at shard-write time — that avoids the 400-600 KB
    per-row Polars/Arrow metadata cost that previously caused silent OOM on
    11 k-variant runs.

    Parameters
    ----------
    variant_id:
        Canonical `chrN_pos_ref_alt`.
    tissue:
        Tissue label.
    ag_scores:
        Tidy Tier S score frame for this (variant, tissue) from
        ``alphagenome.scores_cache.read_or_compute_scores`` (columns include
        ``col_base``, ``raw_score``, ``quantile_score``), or ``None`` to
        NaN-fill the whole Tier S block.
    tier_s_schema:
        Ordered Tier S column list for the tissue (from
        ``scores_cache.load_or_build_schema``).  Guarantees a fixed AG column
        set across all variants of the run.
    dft_per_modality:
        `{modality: {F_1: ..., F_2: ..., …}}` from
        `spectral.features.compute_all_dft_features` applied per modality.
    graph_features:
        Dict from `graph.features.compute_graph_features`. Missing keys are
        zero-filled by `_graph_columns`.
    finemap_result:
        ``FineMapResult`` for the locus, or ``None`` if the locus has no
        SuSiE-RSS fit (NaN-fills the 6 finemap__* columns).
    gpw_features:
        ``{key: float}`` dict from ``epispectra.wavelet.gpw.compute_gpw_features``
        for this VARIANT (v0.3.2: per-variant, was per-locus in v0.3.1), or
        ``None`` to NaN-fill all 28 gpw__* columns.
    agw_features:
        ``{key: float}`` dict from ``epispectra.wavelet.agw.compute_agw_features``
        for this (variant, tissue) pair, or ``None`` to NaN-fill the full block.
    available_agw_modalities:
        ``M_t`` per v3_02 §2.3 — modalities AlphaGenome covers for this tissue.
        Default is the full 4-modality set; missing modalities NaN-fill.
    dft_boundary_per_modality:
        Optional `{modality: {...}}` with chromosome-end DFT metadata. When
        provided, columns are emitted as `dft_<modality>__boundary_*`.

    Returns
    -------
    pl.DataFrame
        Single-row with columns:
        `variant_id`, `tissue`, `ag__*`, `dft_*`, `graph__*`, `finemap__*`,
        `gpw__*`, `agw__*`.
    """
    row = assemble_feature_dict(
        variant_id=variant_id,
        tissue=tissue,
        ag_scores=ag_scores,
        tier_s_schema=tier_s_schema,
        dft_per_modality=dft_per_modality,
        graph_features=graph_features,
        finemap_result=finemap_result,
        gpw_features=gpw_features,
        agw_features=agw_features,
        available_agw_modalities=available_agw_modalities,
        dft_boundary_per_modality=dft_boundary_per_modality,
    )
    return pl.DataFrame([row])
