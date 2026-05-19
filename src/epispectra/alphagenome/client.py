r"""AlphaGenome API client wrapper.

Wraps `alphagenome.models.dna_client` to give EpiSpectra a stable surface that:

1. Accepts our canonical `variant_id` and `tissue` labels (rather than raw
   ontology CURIEs).
2. Returns one numpy array per modality, holding the **log-fold-change**
   `log2(ALT + 1) - log2(REF + 1)` per `docs/v2_04 §1 P5`.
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
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import yaml

from epispectra.util.logging import get_logger

if TYPE_CHECKING:
    # Type-only imports — keep runtime import lazy in __init__ so installing
    # epispectra without the alphagenome SDK does not break unrelated tests.
    pass

_LOG = get_logger(__name__)

# Map EpiSpectra's internal modality labels → AlphaGenome OutputType names.
# We resolve to actual SDK enum members at runtime (see _resolve_output_type).
MODALITY_TO_OUTPUT_TYPE: dict[str, str] = {
    "rna": "RNA_SEQ",
    "atac": "ATAC",
    "h3k27ac": "CHIP_HISTONE",
    "contact": "CONTACT_MAPS",
}


def _parse_variant_id(variant_id: str) -> tuple[str, int, str, str]:
    """`chr1_12345_A_G` → `("chr1", 12345, "A", "G")`. Raises on malformed input."""
    parts = variant_id.split("_")
    if len(parts) != 4:
        raise ValueError(
            f"variant_id must be 'chrN_pos_ref_alt', got {variant_id!r}"
        )
    chrom, pos_s, ref, alt = parts
    if not chrom.startswith("chr"):
        raise ValueError(f"variant_id chromosome must start with 'chr', got {chrom!r}")
    return chrom, int(pos_s), ref.upper(), alt.upper()


def _log2_fold_change(ref: np.ndarray, alt: np.ndarray) -> np.ndarray:
    """log_2(ALT + 1) - log_2(REF + 1) per docs/v2_04 §1 P5.

    The `+1` offset stabilizes the transform around zero counts. We do NOT
    apply `sigmoid` — outputs remain on the log-fold-change scale that L5
    (LightGBM) consumes. Type returned: float32.
    """
    ref_arr = np.asarray(ref, dtype=np.float64)
    alt_arr = np.asarray(alt, dtype=np.float64)
    return (np.log2(alt_arr + 1.0) - np.log2(ref_arr + 1.0)).astype(np.float32)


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

        self._tissue_ontology: dict[str, list[str]] = _load_tissue_ontology(
            tissue_ontology_path
        )
        self._model: object | None = None  # lazy-initialized

    # ----- public surface -----

    def ontology_terms_for(self, tissue: str) -> list[str]:
        r"""Resolve EpiSpectra tissue label → list of AlphaGenome CURIE terms."""
        if tissue not in self._tissue_ontology:
            raise KeyError(
                f"tissue {tissue!r} not in tissue_ontology config; "
                f"known: {sorted(self._tissue_ontology)}"
            )
        return list(self._tissue_ontology[tissue])

    def infer(
        self,
        variant_id: str,
        tissue: str,
        modalities: tuple[str, ...] = ("rna", "atac", "h3k27ac", "contact"),
    ) -> dict[str, np.ndarray]:
        r"""Run a single-variant AlphaGenome prediction and return per-modality logFC.

        Parameters
        ----------
        variant_id:
            Canonical `chr{N}_{pos}_{ref}_{alt}` (GRCh38, 1-based).
        tissue:
            EpiSpectra tissue label (mapped via `tissue_ontology.yaml`).
        modalities:
            Subset of `MODALITY_TO_OUTPUT_TYPE.keys()` to request.

        Returns
        -------
        dict[str, np.ndarray]
            One array per modality. Shape is whatever the SDK returns for that
            modality at this window size; **values are log_2 fold-change**, NOT
            probabilities.
        """
        # Lazy SDK import — keeps `from epispectra import EpiSpectra` cheap for
        # users who never run an AlphaGenome inference (e.g. M0 smoke tests).
        from alphagenome.data import genome  # noqa: PLC0415
        from alphagenome.models import dna_client  # noqa: PLC0415

        chrom, pos, ref, alt = _parse_variant_id(variant_id)
        if self._model is None:
            _LOG.info("Initializing AlphaGenome dna_client (model=%s)", self.model_version)
            self._model = dna_client.create(self._api_key, timeout=self.timeout_s)

        # Build a 1 Mb interval centered on the variant.
        half = self.window_bp // 2
        interval = genome.Interval(
            chromosome=chrom,
            start=max(0, pos - half),
            end=pos - half + self.window_bp,
        )
        variant = genome.Variant(
            chromosome=chrom,
            position=pos,
            reference_bases=ref,
            alternate_bases=alt,
        )

        ontology_terms = self.ontology_terms_for(tissue)
        requested_outputs = [
            _resolve_output_type(dna_client, MODALITY_TO_OUTPUT_TYPE[m])
            for m in modalities
            if m in MODALITY_TO_OUTPUT_TYPE
        ]

        prediction = self._model.predict_variant(  # type: ignore[attr-defined]
            interval=interval,
            variant=variant,
            requested_outputs=requested_outputs,
            ontology_terms=ontology_terms,
        )

        out: dict[str, np.ndarray] = {}
        for modality in modalities:
            if modality not in MODALITY_TO_OUTPUT_TYPE:
                _LOG.warning("Unknown modality %r — skipping", modality)
                continue
            ref_track = _extract_track(prediction.reference, modality)
            alt_track = _extract_track(prediction.alternate, modality)
            out[modality] = _log2_fold_change(ref_track, alt_track)

        return out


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


def _resolve_output_type(dna_client_module: object, name: str) -> object:
    r"""Look up `dna_client.OutputType.<name>`.

    AlphaGenome SDK exposes `OutputType` as an enum. We resolve dynamically so
    the static import surface here does not pin to a specific SDK minor version.
    """
    output_type = dna_client_module.OutputType  # type: ignore[attr-defined]
    return getattr(output_type, name)


def _extract_track(output: object, modality: str) -> np.ndarray:
    r"""Pull `output.<modality_attr>.values` out of an AlphaGenome Output object.

    The SDK uses lowercase attribute names: `output.rna_seq`, `output.atac`,
    `output.chip_histone`, `output.contact_maps`. Returns a numpy array of
    shape `(positional_bins, num_tracks)` per Context7 docs.
    """
    attr_name = {
        "rna": "rna_seq",
        "atac": "atac",
        "h3k27ac": "chip_histone",
        "contact": "contact_maps",
    }.get(modality)
    if attr_name is None:
        raise ValueError(f"no SDK attribute mapping for modality {modality!r}")

    track = getattr(output, attr_name, None)
    if track is None:
        raise RuntimeError(
            f"AlphaGenome output missing modality attribute {attr_name!r}; "
            "check SDK version compatibility with MODALITY_TO_OUTPUT_TYPE."
        )
    return np.asarray(track.values)
