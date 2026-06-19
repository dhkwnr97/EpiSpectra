"""Zarr cache key construction and AlphaGenome client helpers.

Math/stat discipline (§0.5): AlphaGenome REF/ALT effect transforms must remain
modality-qualified and covered by paired tests against hand-computed references.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from epispectra.alphagenome.cache import (
    cache_exists,
    read_zarr_array,
    write_zarr_array,
    zarr_store_for,
)
from epispectra.alphagenome.client import (
    AlphaGenomeClient,
    _fixed_width_interval_bounds,
    _log2_fold_change,
    _modality_effect,
    _parse_variant_id,
)


class DummyAlphaGenomeClient(AlphaGenomeClient):
    """Test double that avoids constructing the real AlphaGenome SDK client."""

    def __init__(
        self,
        tissue_ontology: dict[str, list[str]],
        supported_terms_by_modality: dict[str, set[str]],
    ) -> None:
        self._tissue_ontology = tissue_ontology
        self._supported_terms_by_modality = supported_terms_by_modality

    def supported_ontology_terms_by_modality(
        self,
        modalities: tuple[str, ...],
    ) -> dict[str, set[str]]:
        return {
            modality: set(self._supported_terms_by_modality.get(modality, set()))
            for modality in modalities
        }


def test_zarr_path_layout(tmp_path: Path) -> None:
    """Path = `{root}/{model_version}/{variant_id}/{tissue}/{modality}.zarr`."""
    path = zarr_store_for(
        variant_id="chr1_12345_A_G",
        tissue="cortex",
        model_version="alphagenome-1.0.2",
        modality="atac",
        root=tmp_path,
    )
    assert path == tmp_path / "alphagenome-1.0.2" / "chr1_12345_A_G" / "cortex" / "atac.zarr"


def test_zarr_path_rejects_unknown_modality(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="modality must be one of"):
        zarr_store_for(
            variant_id="chr1_12345_A_G",
            tissue="cortex",
            model_version="alphagenome-1.0.2",
            modality="not_a_modality",
            root=tmp_path,
        )


def test_cache_exists_returns_false_when_absent(tmp_path: Path) -> None:
    assert not cache_exists(
        "chr1_1_A_G",
        "cortex",
        "alphagenome-1.0.2",
        "rna",
        root=tmp_path,
    )


def test_write_read_roundtrip(tmp_path: Path) -> None:
    arr = np.random.default_rng(42).standard_normal((128, 4)).astype(np.float32)
    write_zarr_array(
        arr,
        "chr1_1_A_G",
        "cortex",
        "alphagenome-1.0.2",
        "rna",
        root=tmp_path,
    )
    assert cache_exists(
        "chr1_1_A_G",
        "cortex",
        "alphagenome-1.0.2",
        "rna",
        root=tmp_path,
    )
    loaded = read_zarr_array(
        "chr1_1_A_G",
        "cortex",
        "alphagenome-1.0.2",
        "rna",
        root=tmp_path,
    )
    assert loaded.shape == arr.shape
    assert loaded.dtype == np.float32
    np.testing.assert_array_equal(loaded, arr)


def test_parse_variant_id_canonical() -> None:
    chrom, pos, ref, alt = _parse_variant_id("chr22_36201698_A_C")
    assert (chrom, pos, ref, alt) == ("chr22", 36_201_698, "A", "C")


@pytest.mark.parametrize(
    "bad_id, reason",
    [
        ("chr1_12345_A", "too few fields"),
        ("chr1_12345_A_G_extra", "too many fields"),
        ("1_12345_A_G", "missing chr prefix"),
    ],
)
def test_parse_variant_id_rejects_malformed(bad_id: str, reason: str) -> None:
    with pytest.raises(ValueError):
        _parse_variant_id(bad_id)
    _ = reason  # documented in parametrize id


def test_fixed_width_interval_bounds_clamp_chromosome_start() -> None:
    start, end = _fixed_width_interval_bounds(position=427_295, window_bp=1_048_576)

    assert start == 0
    assert end == 1_048_576
    assert end - start == 1_048_576


def test_fixed_width_interval_bounds_center_variant_when_possible() -> None:
    start, end = _fixed_width_interval_bounds(position=36_201_698, window_bp=1_048_576)

    assert (start, end) == (35_677_410, 36_725_986)


def test_validate_tissue_rejects_terms_not_supported_by_alphagenome() -> None:
    client = DummyAlphaGenomeClient(
        tissue_ontology={"cortex": ["UBERON:0001870", "UBERON:0001950"]},
        supported_terms_by_modality={"rna": {"UBERON:0001870"}},
    )

    with pytest.raises(ValueError, match="Unsupported AlphaGenome ontology term"):
        client.validate_tissue("cortex", modalities=("rna",))


def test_validate_tissue_rejects_missing_modality_coverage() -> None:
    client = DummyAlphaGenomeClient(
        tissue_ontology={"cortex": ["UBERON:0001870"]},
        supported_terms_by_modality={
            "rna": {"UBERON:0001870"},
            "atac": set(),
        },
    )

    with pytest.raises(ValueError, match="no AlphaGenome tracks for modality"):
        client.validate_tissue("cortex", modalities=("rna", "atac"))


@pytest.mark.math
def test_log2_fold_change_matches_hand_computed() -> None:
    """logFC = log2(ALT+1) - log2(REF+1) per docs/v2_04 §1 P5.

    Cross-check against an independent NumPy computation: we never apply
    sigmoid, and `+1` offset stabilizes around zero counts. Tolerance is
    float32-precision (rtol=1e-6 would over-specify a float32 path).
    """
    ref = np.array([0.0, 1.0, 4.0, 100.0], dtype=np.float64)
    alt = np.array([0.0, 3.0, 4.0, 50.0], dtype=np.float64)

    got = _log2_fold_change(ref, alt)
    expected = np.log2(alt + 1.0) - np.log2(ref + 1.0)

    assert got.dtype == np.float32
    np.testing.assert_allclose(got, expected, rtol=1e-5, atol=1e-7)


@pytest.mark.math
def test_log2_fold_change_zero_when_ref_equals_alt() -> None:
    """Identity case: REF == ALT → logFC ≡ 0 for all positions."""
    ref = np.array([0.0, 1.0, 1000.0], dtype=np.float64)
    alt = ref.copy()
    got = _log2_fold_change(ref, alt)
    np.testing.assert_array_equal(got, np.zeros_like(got))


@pytest.mark.math
def test_log2_fold_change_sign_convention() -> None:
    """ALT > REF must yield positive logFC; ALT < REF negative.

    This is the elementary sign convention that downstream feature
    interpretation depends on. A flipped sign would invert all SHAP
    attributions silently.
    """
    ref = np.array([4.0, 100.0], dtype=np.float64)
    alt = np.array([8.0, 50.0], dtype=np.float64)
    got = _log2_fold_change(ref, alt)
    assert got[0] > 0, "ALT(8) > REF(4) must give positive logFC"
    assert got[1] < 0, "ALT(50) < REF(100) must give negative logFC"


@pytest.mark.math
def test_log2_fold_change_rejects_values_outside_log1p_domain() -> None:
    ref = np.array([-1.0, 0.0], dtype=np.float64)
    alt = np.array([0.0, 1.0], dtype=np.float64)

    with pytest.raises(ValueError, match="cannot compute log2"):
        _log2_fold_change(ref, alt)


@pytest.mark.math
def test_contact_modality_effect_accepts_negative_normalized_contacts() -> None:
    ref = np.array([[-1.25, 0.5], [1.0, -0.25]], dtype=np.float64)
    alt = np.array([[-1.0, 0.25], [1.5, -0.75]], dtype=np.float64)

    got = _modality_effect("contact", ref, alt)

    assert got.dtype == np.float32
    np.testing.assert_array_equal(got, (alt - ref).astype(np.float32))


@pytest.mark.math
def test_non_contact_modality_effect_keeps_logfc_domain_checks() -> None:
    ref = np.array([-1.25, 0.0], dtype=np.float64)
    alt = np.array([0.0, 1.0], dtype=np.float64)

    with pytest.raises(ValueError, match="cannot compute log2"):
        _modality_effect("rna", ref, alt)
