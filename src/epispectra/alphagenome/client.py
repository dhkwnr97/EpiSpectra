r"""AlphaGenome API client wrapper.

Wraps `alphagenome.models.dna_client` to give EpiSpectra a stable surface that:

1. Accepts our canonical `variant_id` and `tissue` labels (rather than raw
   ontology CURIEs).
2. Returns one numpy array per modality, holding the modality-specific
   AlphaGenome REF/ALT effect array.
3. Never applies `sigmoid` (P5 violation guard).
4. Validates tissue terms against the AlphaGenome SDK's supported ontology
   list before issuing requests.

Per Context7 (alphagenome SDK):
- `dna_client.create(api_key)` returns a model.
- `model.predict_variant(interval, variant, requested_outputs, ontology_terms)`
  returns an object with `.reference.<modality>` and `.alternate.<modality>`,
  each carrying `.values` (positional_bins, num_tracks) and `.resolution`.
- Supported sequence lengths: 16 KB, 100 KB, 500 KB, 1 MB. We use
  `dna_client.SEQUENCE_LENGTH_1MB` per blueprint.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
import polars as pl
import yaml

from epispectra.alphagenome.modalities import (
    AG_MODALITY_TO_METADATA_ATTR,
    CANONICAL_AG_MODALITIES,
    LOG2_DELTA_MODALITIES,
    RAW_DELTA_MODALITIES,
    validate_modalities,
    validate_modality,
)
from epispectra.util.logging import get_logger

if TYPE_CHECKING:
    # Type-only imports — keep runtime import lazy in __init__ so installing
    # epispectra without the alphagenome SDK does not break unrelated tests.
    pass

_LOG = get_logger(__name__)

FloatArray = npt.NDArray[np.float32 | np.float64]
AlphaGenomeTrackBundle = dict[str, dict[str, npt.NDArray[np.float32]]]

# Map EpiSpectra's internal modality labels → AlphaGenome OutputType names.
# We resolve to actual SDK enum members at runtime (see _resolve_output_type).
MODALITY_TO_OUTPUT_TYPE: dict[str, str] = {
    "rna_seq": "RNA_SEQ",
    "atac": "ATAC",
    "chip_histone": "CHIP_HISTONE",
    "contact_maps": "CONTACT_MAPS",
}

MODALITY_TO_METADATA_ATTR = AG_MODALITY_TO_METADATA_ATTR

# ---------------------------------------------------------------------------
# v0.3.3 "Tier S" variant-scoring spec.
#
# Instead of flattening the raw (B_m bins x K_m tracks) prediction into ~5000
# anonymous columns, we collapse the position axis with AlphaGenome's own
# variant scorers (one scalar per track: raw_score + GnomAD-background
# quantile_score).  Each (modality -> scorer) below maps to one or more
# ``scorer_tag``s, which become part of the stable column name
# ``ag__{modality}__{track}__{scorer_tag}__{raw|quantile}``.
#
# The RNA gene-centric scorer is aggregated to a per-variant scalar in TWO ways
# (user-chosen, v0.3.3): ``genemask_lfc_maxgene`` (max |LFC| over genes in the
# window) and ``genemask_lfc_nearestgene`` (the gene whose TSS is closest to the
# variant).  The latter reads gene coordinates from the scorer's AnnData ``obs``
# (``tidy_scores`` drops coordinates), so no external GTF is required.
TIER_S_SCORERS_SPEC: dict[str, dict[str, Any]] = {
    "atac": {
        "output_type": "ATAC",
        "scorer": "CenterMaskScorer",
        "width": 501,
        "aggregation_type": "DIFF_LOG2_SUM",
        "scorer_tags": ("center501",),
    },
    "chip_histone": {
        "output_type": "CHIP_HISTONE",
        "scorer": "CenterMaskScorer",
        "width": 2001,
        "aggregation_type": "DIFF_LOG2_SUM",
        "scorer_tags": ("center2001",),
    },
    "rna_seq": {
        "output_type": "RNA_SEQ",
        "scorer": "GeneMaskLFCScorer",
        "scorer_tags": ("genemask_lfc_maxgene", "genemask_lfc_nearestgene"),
    },
    "contact_maps": {
        "output_type": "CONTACT_MAPS",
        "scorer": "ContactMapScorer",
        "scorer_tags": ("contactmap",),
    },
}

# Output of `AlphaGenomeClient.score`: one tidy row per emitted Tier S scalar.
TIER_S_SCORE_COLUMNS: tuple[str, ...] = (
    "variant_id",
    "tissue",
    "modality",
    "track_name",
    "ontology_curie",
    "scorer_tag",
    "gene_name",
    "col_base",
    "raw_score",
    "quantile_score",
)

# Explicit dtypes so an empty score frame (no tracks for a tissue) round-trips
# through parquet with the same schema as a populated one.
_EMPTY_SCORE_SCHEMA: dict[str, Any] = {
    "variant_id": pl.Utf8,
    "tissue": pl.Utf8,
    "modality": pl.Utf8,
    "track_name": pl.Utf8,
    "ontology_curie": pl.Utf8,
    "scorer_tag": pl.Utf8,
    "gene_name": pl.Utf8,
    "col_base": pl.Utf8,
    "raw_score": pl.Float64,
    "quantile_score": pl.Float64,
}

_GENE_COORD_CANDIDATES: dict[str, tuple[str, ...]] = {
    "start": ("Start", "gene_start", "start", "gene_body_start"),
    "end": ("End", "gene_end", "end", "gene_body_end"),
    "strand": ("Strand", "gene_strand", "strand"),
    "gene_id": ("gene_id", "gene_ids", "gene"),
}


def sanitize_token(value: str) -> str:
    r"""Collapse any run of non-alphanumeric chars to ``_`` for column names."""
    return re.sub(r"[^0-9A-Za-z]+", "_", str(value)).strip("_")


def tier_s_col_base(modality: str, track_name: str, scorer_tag: str) -> str:
    r"""Canonical Tier S column stem (without the ``__raw`` / ``__quantile`` tail)."""
    return f"ag__{modality}__{sanitize_token(track_name)}__{scorer_tag}"


def _parse_variant_id(variant_id: str) -> tuple[str, int, str, str]:
    """`chr1_12345_A_G` → `("chr1", 12345, "A", "G")`. Raises on malformed input."""
    parts = variant_id.split("_")
    if len(parts) != 4:
        raise ValueError(f"variant_id must be 'chrN_pos_ref_alt', got {variant_id!r}")
    chrom, pos_s, ref, alt = parts
    if not chrom.startswith("chr"):
        raise ValueError(f"variant_id chromosome must start with 'chr', got {chrom!r}")
    return chrom, int(pos_s), ref.upper(), alt.upper()


def _fixed_width_interval_bounds(position: int, window_bp: int) -> tuple[int, int]:
    r"""Return fixed-width interval bounds centered on a 1-based variant position."""
    if window_bp <= 0:
        raise ValueError(f"window_bp must be positive, got {window_bp}")
    half = window_bp // 2
    start = position - half
    end = start + window_bp
    if start < 0:
        start = 0
        end = window_bp
    return start, end


def _log2_fold_change(ref: FloatArray, alt: FloatArray) -> npt.NDArray[np.float32]:
    """log_2(ALT + 1) - log_2(REF + 1) per docs/v2_04 §1 P5.

    The `+1` offset stabilizes the transform around zero counts. We do NOT
    apply `sigmoid`; non-contact outputs remain on the log-fold-change scale
    that L5 (LightGBM) consumes. Type returned: float32.
    """
    ref_arr = np.asarray(ref, dtype=np.float64)
    alt_arr = np.asarray(alt, dtype=np.float64)
    if np.any(ref_arr <= -1.0) or np.any(alt_arr <= -1.0):
        raise ValueError(
            "cannot compute log2(ALT + 1) - log2(REF + 1): "
            "AlphaGenome REF/ALT values must be > -1 before the +1 offset"
        )
    logfc = np.log2(alt_arr + 1.0) - np.log2(ref_arr + 1.0)
    if not np.all(np.isfinite(logfc)):
        raise ValueError("AlphaGenome non-contact logFC contains non-finite values")
    return logfc.astype(np.float32)


def _contact_delta(ref: FloatArray, alt: FloatArray) -> npt.NDArray[np.float32]:
    r"""ALT - REF for AlphaGenome normalized contact-map outputs."""
    ref_arr = np.asarray(ref, dtype=np.float64)
    alt_arr = np.asarray(alt, dtype=np.float64)
    delta = alt_arr - ref_arr
    if not np.all(np.isfinite(delta)):
        raise ValueError("AlphaGenome contact delta contains non-finite values")
    return delta.astype(np.float32)


def _modality_effect(
    modality: str,
    ref: FloatArray,
    alt: FloatArray,
) -> npt.NDArray[np.float32]:
    r"""Compute EpiSpectra's canonical AlphaGenome REF/ALT effect array."""
    modality = validate_modality(modality)

    if modality in RAW_DELTA_MODALITIES:
        return _contact_delta(ref, alt)

    if modality in LOG2_DELTA_MODALITIES:
        return _log2_fold_change(ref, alt)

    raise ValueError(f"unhandled AlphaGenome modality {modality!r}")


class AlphaGenomeClient:
    r"""Thin wrapper around the AlphaGenome SDK.

    Parameters
    ----------
    api_key:
        AlphaGenome API key. If `None`, falls back to `$ALPHAGENOME_API_KEY`.
    model_version:
        Pinned model version string. Written into every Zarr cache key so
        cached inferences invalidate cleanly on model upgrades.
    tissue_ontology_path:
        YAML file mapping EpiSpectra tissue labels → CURIE ontology terms.
        Default `configs/tissue_ontology.yaml`.
    window_bp:
        Interval width centered on the variant. Must be one of AlphaGenome's
        supported lengths: 16_384 / 102_400 / 524_288 / 1_048_576.
    timeout_s:
        gRPC timeout in seconds passed to `dna_client.create`.

    Notes
    -----
    Construction is cheap — we defer the actual `dna_client.create` call until
    the first `infer()` so unit tests that mock `infer` never need a real
    API key.
    """

    def __init__(
        self,
        api_key: str | None = None,
        model_version: str = "alphagenome-1.0.2",
        tissue_ontology_path: Path = Path("configs/tissue_ontology.yaml"),
        window_bp: int = 1_048_576,
        timeout_s: float = 60.0,
    ) -> None:
        key = api_key if api_key is not None else os.environ.get("ALPHAGENOME_API_KEY")
        if not key:
            raise ValueError(
                "AlphaGenomeClient requires an API key (constructor arg or "
                "$ALPHAGENOME_API_KEY env var). Get one from "
                "https://deepmind.google.com/science/alphagenome ."
            )
        self._api_key: str = key
        self.model_version: str = model_version
        self.window_bp: int = window_bp
        self.timeout_s: float = timeout_s

        self._tissue_ontology: dict[str, list[str]] = _load_tissue_ontology(tissue_ontology_path)
        self._model: Any | None = None  # lazy-initialized
        self._supported_ontology_cache: dict[tuple[str, ...], dict[str, set[str]]] = {}

    # ----- public surface -----

    def ontology_terms_for(self, tissue: str) -> list[str]:
        r"""Resolve EpiSpectra tissue label → list of AlphaGenome CURIE terms."""
        if tissue not in self._tissue_ontology:
            raise KeyError(
                f"tissue {tissue!r} not in tissue_ontology config; "
                f"known: {sorted(self._tissue_ontology)}"
            )
        return list(self._tissue_ontology[tissue])

    def supported_ontology_terms_by_modality(
        self,
        modalities: tuple[str, ...],
    ) -> dict[str, set[str]]:
        r"""Return AlphaGenome-supported ontology CURIEs for each requested modality.

        Context7 AlphaGenome docs expose `DnaClient.output_metadata()`, whose
        per-modality DataFrames include an `ontology_curie` column. We use that
        live metadata as the source of truth rather than maintaining a stale
        hard-coded allow-list in EpiSpectra.
        """
        modalities = validate_modalities(modalities)
        cache_key = tuple(sorted(modalities))

        if cache_key in self._supported_ontology_cache:
            cached = self._supported_ontology_cache[cache_key]
            return {modality: set(cached[modality]) for modality in modalities}

        from alphagenome.models import dna_client

        if self._model is None:
            _LOG.info("Initializing AlphaGenome dna_client (model=%s)", self.model_version)
            self._model = dna_client.create(self._api_key, timeout=self.timeout_s)

        metadata = self._model.output_metadata()
        supported_by_modality: dict[str, set[str]] = {}
        for modality in modalities:
            attr_name = MODALITY_TO_METADATA_ATTR.get(modality)
            if attr_name is None:
                raise ValueError(f"unknown AlphaGenome modality {modality!r}")
            modality_metadata = getattr(metadata, attr_name, None)
            if modality_metadata is None or "ontology_curie" not in modality_metadata:
                supported_by_modality[modality] = set()
                continue
            curies = modality_metadata["ontology_curie"].dropna().astype(str).unique()
            supported_by_modality[modality] = {str(curie) for curie in curies}

        self._supported_ontology_cache[cache_key] = supported_by_modality
        return {modality: set(supported_by_modality[modality]) for modality in modalities}

    def validate_tissue(
        self,
        tissue: str,
        modalities: tuple[str, ...] = CANONICAL_AG_MODALITIES,
    ) -> list[str]:
        r"""Validate and return the ontology terms for an EpiSpectra tissue label."""
        ontology_terms = self.ontology_terms_for(tissue)
        supported_by_modality = self.supported_ontology_terms_by_modality(modalities)
        for modality in modalities:
            supported_terms = supported_by_modality.get(modality, set())
            if not supported_terms:
                raise ValueError(
                    f"tissue {tissue!r} has no AlphaGenome tracks for modality {modality!r}. "
                    "Use a modality-compatible tissue term or precompute a supported subset."
                )
            unsupported = sorted(set(ontology_terms) - supported_terms)
            if unsupported:
                raise ValueError(
                    f"Unsupported AlphaGenome ontology term(s) for tissue {tissue!r} "
                    f"and modality {modality!r}: {', '.join(unsupported)}. "
                    "Update configs/tissue_ontology.yaml from AlphaGenome "
                    "output_metadata().ontology_curie values."
                )
        return ontology_terms

    def validate_tissues(
        self,
        tissues: tuple[str, ...],
        modalities: tuple[str, ...] = CANONICAL_AG_MODALITIES,
    ) -> None:
        r"""Validate all tissue labels before starting a long batch run."""
        for tissue in tissues:
            self.validate_tissue(tissue, modalities)

    def infer(
        self,
        variant_id: str,
        tissue: str,
        modalities: tuple[str, ...] = CANONICAL_AG_MODALITIES,
        return_case_a: bool = False,
    ) -> dict[str, npt.NDArray[np.float32]] | AlphaGenomeTrackBundle:
        r"""Run AlphaGenome prediction.

        If return_case_a=False:
            Return legacy effect-only arrays:
                {modality: delta_or_logfc}

        If return_case_a=True:
            Return Case A bundles:
                {
                    modality: {
                        "ref": ref_track,
                        "alt": alt_track,
                        "delta": delta_or_logfc,
                    }
                }
        """
        modalities = validate_modalities(modalities)
        
        from alphagenome.data import genome
        from alphagenome.models import dna_client

        chrom, pos, ref, alt = _parse_variant_id(variant_id)
        if self._model is None:
            _LOG.info("Initializing AlphaGenome dna_client (model=%s)", self.model_version)
            self._model = dna_client.create(self._api_key, timeout=self.timeout_s)

        start, end = _fixed_width_interval_bounds(pos, self.window_bp)
        interval = genome.Interval(
            chromosome=chrom,
            start=start,
            end=end,
        )
        variant = genome.Variant(
            chromosome=chrom,
            position=pos,
            reference_bases=ref,
            alternate_bases=alt,
        )

        ontology_terms = self.validate_tissue(tissue, modalities)
        requested_outputs: list[Any] = [
            _resolve_output_type(dna_client, MODALITY_TO_OUTPUT_TYPE[m])
            for m in modalities
            if m in MODALITY_TO_OUTPUT_TYPE
        ]

        prediction = self._model.predict_variant(
            interval=interval,
            variant=variant,
            requested_outputs=requested_outputs,
            ontology_terms=ontology_terms,
        )

        if return_case_a:
            out_case_a: AlphaGenomeTrackBundle = {}
            for modality in modalities:
                if modality not in MODALITY_TO_OUTPUT_TYPE:
                    _LOG.warning("Unknown modality %r — skipping", modality)
                    continue

                ref_track = np.asarray(
                    _extract_track(prediction.reference, modality),
                    dtype=np.float32,
                )
                alt_track = np.asarray(
                    _extract_track(prediction.alternate, modality),
                    dtype=np.float32,
                )
                delta_track = _modality_effect(modality, ref_track, alt_track)

                out_case_a[modality] = {
                    "ref": ref_track,
                    "alt": alt_track,
                    "delta": delta_track,
                }

            return out_case_a

        out: dict[str, npt.NDArray[np.float32]] = {}
        for modality in modalities:
            if modality not in MODALITY_TO_OUTPUT_TYPE:
                _LOG.warning("Unknown modality %r — skipping", modality)
                continue

            ref_track = _extract_track(prediction.reference, modality)
            alt_track = _extract_track(prediction.alternate, modality)
            out[modality] = _modality_effect(modality, ref_track, alt_track)

        return out

    def score(
        self,
        variant_id: str,
        tissue: str,
        modalities: tuple[str, ...] = CANONICAL_AG_MODALITIES,
    ) -> pl.DataFrame:
        r"""Run AlphaGenome **variant scoring** (v0.3.3 "Tier S").

        Calls ``model.score_variant`` with the per-modality scorers in
        ``TIER_S_SCORERS_SPEC``, flattens with ``variant_scorers.tidy_scores``,
        filters tracks to the tissue's ontology CURIEs, and collapses the RNA
        gene-centric scorer to two per-variant scalars (``maxgene`` +
        ``nearestgene``).

        Returns a tidy Polars DataFrame with columns ``TIER_S_SCORE_COLUMNS``
        — one row per emitted Tier S scalar.  Position axis is gone: each row
        is a single ``raw_score`` (+ ``quantile_score`` when available), not a
        per-bin track.  Never applies ``sigmoid`` (scores are already
        modality-appropriate effect sizes).
        """
        modalities = validate_modalities(modalities)

        from alphagenome.data import genome
        from alphagenome.models import dna_client, variant_scorers

        chrom, pos, ref, alt = _parse_variant_id(variant_id)
        if self._model is None:
            _LOG.info("Initializing AlphaGenome dna_client (model=%s)", self.model_version)
            self._model = dna_client.create(self._api_key, timeout=self.timeout_s)

        start, end = _fixed_width_interval_bounds(pos, self.window_bp)
        interval = genome.Interval(chromosome=chrom, start=start, end=end)
        variant = genome.Variant(
            chromosome=chrom,
            position=pos,
            reference_bases=ref,
            alternate_bases=alt,
        )

        ontology_terms = self.validate_tissue(tissue, modalities)
        curies = {str(c) for c in ontology_terms}

        scorers, modality_for_output = _build_tier_s_scorers(
            dna_client, variant_scorers, modalities
        )
        if not scorers:
            return pl.DataFrame(schema=_EMPTY_SCORE_SCHEMA)

        anndata_list = self._model.score_variant(
            interval=interval,
            variant=variant,
            variant_scorers=scorers,
        )

        nearest_gene_id = _nearest_gene_id_from_obs(anndata_list, pos)

        tidy = variant_scorers.tidy_scores(anndata_list, match_gene_strand=True)

        rows = _tidy_scores_to_rows(
            tidy,
            variant_id=variant_id,
            tissue=tissue,
            curies=curies,
            modality_for_output=modality_for_output,
            nearest_gene_id=nearest_gene_id,
        )
        if not rows:
            return pl.DataFrame(schema=_EMPTY_SCORE_SCHEMA)
        return pl.DataFrame(rows).select(TIER_S_SCORE_COLUMNS)


def _build_tier_s_scorers(
    dna_client_module: Any,
    variant_scorers_module: Any,
    modalities: tuple[str, ...],
) -> tuple[list[Any], dict[str, str]]:
    r"""Construct the Tier S scorer objects and an OutputType→modality map.

    Returns ``(scorers, modality_for_output)`` where ``modality_for_output``
    maps the AlphaGenome ``output_type`` string (e.g. ``"RNA_SEQ"``) back to our
    canonical modality key (e.g. ``"rna_seq"``) for row assembly.
    """
    scorers: list[Any] = []
    modality_for_output: dict[str, str] = {}
    for modality in modalities:
        spec = TIER_S_SCORERS_SPEC.get(modality)
        if spec is None:
            _LOG.warning("No Tier S scorer spec for modality %r — skipping", modality)
            continue
        output_name = str(spec["output_type"])
        modality_for_output[output_name] = modality
        output_type = _resolve_output_type(dna_client_module, output_name)
        scorer_cls = getattr(variant_scorers_module, str(spec["scorer"]))
        if spec["scorer"] == "CenterMaskScorer":
            agg = getattr(variant_scorers_module.AggregationType, str(spec["aggregation_type"]))
            scorers.append(
                scorer_cls(
                    requested_output=output_type,
                    width=int(spec["width"]),
                    aggregation_type=agg,
                )
            )
        elif spec["scorer"] == "GeneMaskLFCScorer":
            scorers.append(scorer_cls(requested_output=output_type))
        else:  # ContactMapScorer and any future no-arg scorer
            try:
                scorers.append(scorer_cls(requested_output=output_type))
            except TypeError:
                scorers.append(scorer_cls())
    return scorers, modality_for_output


def _obs_coord_columns(obs: Any) -> dict[str, str] | None:
    r"""Resolve gene-coordinate column names in an AnnData ``obs`` frame.

    Returns ``{"start", "end", "strand", "gene_id"?}`` mapped to the actual
    column names, or ``None`` if the obs frame lacks coordinates (e.g. a
    non-gene-centric scorer's obs).
    """
    cols = set(map(str, getattr(obs, "columns", [])))
    resolved: dict[str, str] = {}
    for key in ("start", "end", "strand"):
        match = next((c for c in _GENE_COORD_CANDIDATES[key] if c in cols), None)
        if match is None:
            return None
        resolved[key] = match
    gene_match = next((c for c in _GENE_COORD_CANDIDATES["gene_id"] if c in cols), None)
    if gene_match is not None:
        resolved["gene_id"] = gene_match
    return resolved


def _nearest_gene_id_from_obs(anndata_list: Any, variant_pos: int) -> str | None:
    r"""Pick the gene whose TSS is closest to ``variant_pos`` from a gene-centric
    scorer's AnnData ``obs`` (TSS = start on ``+`` strand, end on ``-``).

    ``tidy_scores`` drops gene coordinates, so we read them from the raw obs.
    Returns the gene_id (str) of the nearest gene, or ``None`` if no
    gene-centric AnnData with usable coordinates is present.
    """
    for adata in anndata_list:
        obs = getattr(adata, "obs", None)
        if obs is None:
            continue
        coord_cols = _obs_coord_columns(obs)
        if coord_cols is None:
            continue
        best_gene: str | None = None
        best_dist = float("inf")
        gene_id_col = coord_cols.get("gene_id")
        for idx, record in obs.iterrows():
            try:
                gstart = int(record[coord_cols["start"]])
                gend = int(record[coord_cols["end"]])
                strand = str(record[coord_cols["strand"]])
            except (KeyError, ValueError, TypeError):
                continue
            tss = gstart if strand != "-" else gend
            dist = abs(tss - variant_pos)
            if dist < best_dist:
                best_dist = dist
                best_gene = str(record[gene_id_col]) if gene_id_col is not None else str(idx)
        if best_gene is not None:
            return best_gene
    _LOG.warning(
        "Tier S nearestgene: no gene-centric AnnData with coordinates found; "
        "nearestgene columns will be NaN-filled."
    )
    return None


def _col_value(record: Any, name: str) -> float:
    r"""Read a numeric cell from a pandas row, returning NaN when absent/null."""
    try:
        value = record[name]
    except (KeyError, IndexError):
        return float("nan")
    if value is None:
        return float("nan")
    try:
        fvalue = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return fvalue


def _tidy_scores_to_rows(
    tidy: Any,
    *,
    variant_id: str,
    tissue: str,
    curies: set[str],
    modality_for_output: dict[str, str],
    nearest_gene_id: str | None,
) -> list[dict[str, object]]:
    r"""Flatten the ``tidy_scores`` pandas frame into Tier S row dicts.

    One row per (track, scorer_tag).  CenterMask / ContactMap scorers emit one
    row per track; the RNA gene-centric scorer emits two rows per track
    (``maxgene`` + ``nearestgene``).
    """
    if tidy is None or len(tidy) == 0:
        return []

    if "ontology_curie" in tidy.columns:
        tidy = tidy[tidy["ontology_curie"].astype(str).isin(curies)]
    if len(tidy) == 0:
        return []

    rows: list[dict[str, object]] = []

    def _opt_str(value: Any) -> str | None:
        if value is None:
            return None
        try:
            if value != value:  # NaN
                return None
        except (TypeError, ValueError):
            pass
        return str(value)

    def _emit(record: Any, modality: str, scorer_tag: str) -> None:
        track_name = str(record["track_name"])
        rows.append(
            {
                "variant_id": variant_id,
                "tissue": tissue,
                "modality": modality,
                "track_name": track_name,
                "ontology_curie": _opt_str(record.get("ontology_curie")) or "",
                "scorer_tag": scorer_tag,
                "gene_name": _opt_str(record.get("gene_name")),
                "col_base": tier_s_col_base(modality, track_name, scorer_tag),
                "raw_score": _col_value(record, "raw_score"),
                "quantile_score": _col_value(record, "quantile_score"),
            }
        )

    for output_name, modality in modality_for_output.items():
        sub = tidy[tidy["output_type"].astype(str) == output_name]
        if len(sub) == 0:
            continue

        if modality == "rna_seq":
            # maxgene: per track, the row with the largest |raw_score|.
            sub = sub.assign(_abs_raw=sub["raw_score"].abs())
            for _track, grp in sub.groupby("track_name"):
                valid = grp.dropna(subset=["_abs_raw"])
                if len(valid) > 0:
                    _emit(valid.loc[valid["_abs_raw"].idxmax()], modality, "genemask_lfc_maxgene")
                if nearest_gene_id is not None and "gene_id" in grp.columns:
                    near = grp[grp["gene_id"].astype(str) == str(nearest_gene_id)]
                    if len(near) > 0:
                        _emit(near.iloc[0], modality, "genemask_lfc_nearestgene")
        else:
            for _idx, record in sub.iterrows():
                for scorer_tag in TIER_S_SCORERS_SPEC[modality]["scorer_tags"]:
                    _emit(record, modality, scorer_tag)

    return rows


def _load_tissue_ontology(path: Path) -> dict[str, list[str]]:
    r"""Read `configs/tissue_ontology.yaml` → `{tissue: [CURIE, …]}`."""
    if not path.exists():
        raise FileNotFoundError(
            f"tissue ontology config not found at {path}. "
            "M0 ships configs/tissue_ontology.yaml; copy or extend it."
        )
    doc = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    out: dict[str, list[str]] = {}
    for tissue, payload in doc.items():
        if not isinstance(payload, dict) or "ontology_terms" not in payload:
            continue
        out[tissue] = list(payload["ontology_terms"])
    return out


def _resolve_output_type(dna_client_module: Any, name: str) -> Any:
    r"""Look up `dna_client.OutputType.<name>`.

    AlphaGenome SDK exposes `OutputType` as an enum. We resolve dynamically so
    the static import surface here does not pin to a specific SDK minor version.
    """
    output_type = dna_client_module.OutputType
    return getattr(output_type, name)


def _extract_track(output: object, modality: str) -> FloatArray:
    r"""Pull `output.<modality_attr>.values` out of an AlphaGenome Output object.

    The SDK uses lowercase attribute names: `output.rna_seq`, `output.atac`,
    `output.chip_histone`, `output.contact_maps`. Returns a numpy array of
    shape `(positional_bins, num_tracks)` per Context7 docs.
    """
    attr_name = MODALITY_TO_METADATA_ATTR.get(modality)
    if attr_name is None:
        raise ValueError(f"no SDK attribute mapping for modality {modality!r}")

    track = getattr(output, attr_name, None)
    if track is None:
        raise RuntimeError(
            f"AlphaGenome output missing modality attribute {attr_name!r}; "
            "check SDK version compatibility with MODALITY_TO_OUTPUT_TYPE."
        )
    return np.asarray(track.values)
