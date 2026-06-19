"""Structural guard: an LLM cannot fabricate numeric fields outside the schema.

The shell's strict pydantic schemas (extra='forbid', strict=True) make it
structurally impossible for an agent to inject a fake `p_value`, a fake
`significance`, or any other field the project doesn't authorize. This test
makes the guarantee machine-checkable.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from epispectra.shell.schemas import (
    CalibrationReport,
    PredictionSet,
    ShapExplanation,
)

# ----- Fabrication attempts that MUST fail -----


@pytest.mark.parametrize(
    "schema_cls, base, attempted_fake",
    [
        (
            PredictionSet,
            {
                "variant_id": "chr1_1_A_G",
                "tissue": "cortex",
                "prediction_probability_pathogenic": 0.5,
                "labels_in_set": [1],
                "set_contains_pathogenic": True,
            },
            {"p_value": 0.001},  # An LLM-fabricated p-value (P4 antipattern)
        ),
        (
            PredictionSet,
            {
                "variant_id": "chr1_1_A_G",
                "tissue": "cortex",
                "prediction_probability_pathogenic": 0.5,
                "labels_in_set": [1],
                "set_contains_pathogenic": True,
            },
            {"significance": "high"},  # SHAP-as-significance P4 antipattern
        ),
        (
            ShapExplanation,
            {
                "variant_id": "chr1_1_A_G",
                "tissue": "cortex",
                "per_group_abs_shap": {"alphagenome": 0.5},
            },
            {"shap_p_value": 0.001},  # explicit P4 antipattern
        ),
        (
            CalibrationReport,
            {
                "alpha_mapie": 0.10,
                "per_group_quantile": {"cortex": 0.3},
                "coverage_floor": 0.765,
            },
            {"coverage_guarantee_proof": "yes"},  # LLM trying to add a proof claim
        ),
    ],
)
def test_extra_fields_always_rejected(
    schema_cls,
    base: dict[str, object],
    attempted_fake: dict[str, object],
) -> None:
    """Every shell schema must reject extra fields — this is the structural
    P4 enforcement (`docs/v2_04 §1 P4`) and the LLM-hallucination guard
    (`docs/v2_05 §3.2`)."""
    with pytest.raises(ValidationError):
        schema_cls(**base, **attempted_fake)


def test_strict_mode_rejects_string_for_numeric() -> None:
    """An LLM emitting JSON with a string-typed float must fail validation."""
    with pytest.raises(ValidationError):
        PredictionSet(  # type: ignore[call-arg]
            variant_id="x",
            tissue="t",
            prediction_probability_pathogenic="0.5",  # str
            labels_in_set=[1],
            set_contains_pathogenic=True,
        )


def test_strict_mode_rejects_float_for_int() -> None:
    """`labels_in_set` is `list[int]`; floats must fail."""
    with pytest.raises(ValidationError):
        PredictionSet(  # type: ignore[list-item]
            variant_id="x",
            tissue="t",
            prediction_probability_pathogenic=0.5,
            labels_in_set=[1.5],  # not int
            set_contains_pathogenic=True,
        )


def test_p4_warning_present_in_shap_default_note() -> None:
    """The ShapExplanation `note` field defaults to a P4 warning text. An
    LLM cannot omit it (default is set) and cannot replace it with a
    different field (extra='forbid')."""
    exp = ShapExplanation(
        variant_id="x",
        tissue="t",
        per_group_abs_shap={"alphagenome": 0.1},
    )
    lowered = exp.note.lower()
    assert ("not p-value" in lowered) or ("p4" in lowered) or ("not significance" in lowered)


def test_serialize_includes_only_declared_fields() -> None:
    """JSON serialization can only include declared fields — an agent can't
    leak a fabricated field through `model_dump_json()`."""
    exp = PredictionSet(
        variant_id="x",
        tissue="t",
        prediction_probability_pathogenic=0.5,
        labels_in_set=[1],
        set_contains_pathogenic=True,
    )
    payload = exp.model_dump()
    declared = set(PredictionSet.model_fields.keys())
    assert set(payload.keys()) == declared
