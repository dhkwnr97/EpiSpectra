"""Pydantic schemas — strict-mode + extra=forbid is the LLM-hallucination guard.

If an agent ever tries to fabricate a field name not declared in the schema,
ValidationError must fire. This is the structural P4 enforcement: SHAP
attribution is in the schema (with the warning note), but an LLM cannot add
a `p_value` field that isn't declared.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from epispectra.shell.schemas import (
    CacheStatus,
    CalibrationReport,
    CredibleSetResult,
    GraphFeatures,
    PredictionSet,
    ShapExplanation,
    SpectralFeatures,
    VCFRowInput,
)


def test_vcf_row_input_to_variant_id() -> None:
    vcf = VCFRowInput(chromosome="chr1", position=12345, ref="A", alt="g")
    assert vcf.to_variant_id() == "chr1_12345_A_G"


def test_vcf_row_input_rejects_bad_position() -> None:
    with pytest.raises(ValidationError):
        VCFRowInput(chromosome="chr1", position=0, ref="A", alt="G")
    with pytest.raises(ValidationError):
        VCFRowInput(chromosome="chr1", position=-5, ref="A", alt="G")


def test_vcf_row_input_rejects_multibase_allele() -> None:
    with pytest.raises(ValidationError):
        VCFRowInput(chromosome="chr1", position=10, ref="AC", alt="G")


@pytest.mark.parametrize(
    "model_cls, valid_kwargs",
    [
        (
            PredictionSet,
            {
                "variant_id": "chr1_1_A_G",
                "tissue": "cortex",
                "prediction_probability_pathogenic": 0.42,
                "labels_in_set": [0, 1],
                "set_contains_pathogenic": True,
            },
        ),
        (CredibleSetResult, {"locus": "chr1:1-2", "tissue": "cortex"}),
        (
            SpectralFeatures,
            {
                "variant_id": "chr1_1_A_G",
                "tissue": "cortex",
                "modality": "atac",
                "k_star": 250,
            },
        ),
        (
            GraphFeatures,
            {
                "variant_id": "chr1_1_A_G",
                "tissue": "cortex",
                "dirichlet_energy": 0.5,
                "smoothed_2hop": 0.1,
                "smoothed_3hop": 0.2,
                "local_clustering_coef": 0.3,
            },
        ),
        (
            ShapExplanation,
            {
                "variant_id": "chr1_1_A_G",
                "tissue": "cortex",
                "per_group_abs_shap": {"alphagenome": 1.0},
            },
        ),
        (
            CalibrationReport,
            {
                "alpha_mapie": 0.10,
                "per_group_quantile": {"cortex": 0.3},
                "coverage_floor": 0.765,
            },
        ),
        (CacheStatus, {}),
    ],
)
def test_schemas_reject_extra_fields(model_cls, valid_kwargs: dict[str, object]) -> None:
    """The defining LLM-hallucination guard: extra fields must be rejected
    by every shell schema. This makes the schemas a STRUCTURAL contract."""
    bad_kwargs = {**valid_kwargs, "fabricated_field": "uh oh"}
    with pytest.raises(ValidationError):
        model_cls(**bad_kwargs)


def test_prediction_set_probability_range() -> None:
    with pytest.raises(ValidationError):
        PredictionSet(
            variant_id="x",
            tissue="t",
            prediction_probability_pathogenic=1.5,
            labels_in_set=[],
            set_contains_pathogenic=False,
        )
    with pytest.raises(ValidationError):
        PredictionSet(
            variant_id="x",
            tissue="t",
            prediction_probability_pathogenic=-0.1,
            labels_in_set=[],
            set_contains_pathogenic=False,
        )


def test_prediction_set_alpha_mapie_open_interval() -> None:
    """α_MAPIE must be in (0, 1). 0 and 1 must reject."""
    with pytest.raises(ValidationError):
        PredictionSet(
            variant_id="x",
            tissue="t",
            prediction_probability_pathogenic=0.5,
            labels_in_set=[],
            set_contains_pathogenic=False,
            alpha_mapie=0.0,
        )
    with pytest.raises(ValidationError):
        PredictionSet(
            variant_id="x",
            tissue="t",
            prediction_probability_pathogenic=0.5,
            labels_in_set=[],
            set_contains_pathogenic=False,
            alpha_mapie=1.0,
        )


def test_shap_explanation_note_p4_default() -> None:
    """The P4 warning note is always present on a ShapExplanation."""
    exp = ShapExplanation(
        variant_id="chr1_1_A_G",
        tissue="cortex",
        per_group_abs_shap={"alphagenome": 0.5, "wavelet": 0.2},
    )
    assert (
        "not p-values" in exp.note.lower()
        or "not significance" in exp.note.lower()
        or "p4" in exp.note.lower()
    )


def test_credible_set_coverage_in_open_interval() -> None:
    with pytest.raises(ValidationError):
        CredibleSetResult(locus="chr1:1-2", tissue="t", coverage=1.0)


def test_cache_status_defaults_empty() -> None:
    cs = CacheStatus()
    assert cs.n_variants_cached == 0
    assert cs.n_tissues_cached == 0
    assert cs.zarr_root == ""
    assert cs.artifacts_present == {}
