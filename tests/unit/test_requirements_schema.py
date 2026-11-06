import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import pytest
from pydantic import ValidationError

from cadllm.requirements import (
    CadSpecification,
    Contradiction,
    HoleSpec,
    Readiness,
    SourcedValue,
    SourceType,
    required_field_gate,
)


def _val(v: float, unit: str = "mm") -> SourcedValue:
    return SourcedValue(value=v, unit=unit, source_type=SourceType.USER_STATED)


def test_bracket_missing_everything_asks_focused_questions():
    spec = CadSpecification(object_type="bracket")
    questions = required_field_gate(spec)
    assert spec.readiness() is Readiness.NEED_INFO
    assert any("plate thickness" in q for q in questions)
    assert any("leg" in q for q in questions)
    assert any("mounting-hole" in q for q in questions)
    # must not silently invent values
    assert spec.dimensions == {}


def test_bracket_fully_specified_is_ready():
    spec = CadSpecification(
        object_type="bracket",
        dimensions={
            "plate_thickness": _val(5),
            "leg_length_a": _val(40),
            "leg_length_b": _val(60),
        },
        holes=[
            HoleSpec(
                diameter_mm=_val(6),
                position_xy_mm=(_val(10), _val(10)),
            )
        ],
    )
    questions = required_field_gate(spec)
    assert questions == []
    assert spec.readiness() is Readiness.READY_FOR_GENERATION


def test_spacer_does_not_require_holes():
    spec = CadSpecification(
        object_type="spacer",
        dimensions={
            "outer_diameter": _val(12),
            "inner_diameter": _val(6),
            "height": _val(10),
        },
    )
    questions = required_field_gate(spec)
    assert questions == []
    assert spec.readiness() is Readiness.READY_FOR_GENERATION


def test_contradiction_blocks_readiness_even_if_fields_present():
    spec = CadSpecification(
        object_type="spacer",
        dimensions={
            "outer_diameter": _val(12),
            "inner_diameter": _val(6),
            "height": _val(10),
        },
        contradictions=[
            Contradiction(
                field="height",
                description="Datasheet says 10mm, user message says 12mm",
                candidate_values=["10mm (datasheet)", "12mm (user)"],
            )
        ],
    )
    required_field_gate(spec)
    # Confidence/completeness cannot override an unresolved contradiction.
    assert spec.readiness() is Readiness.VALIDATION_FAILED


def test_unknown_family_does_not_silently_pass():
    spec = CadSpecification(object_type="gear")  # not in the known table yet
    questions = required_field_gate(spec)
    assert spec.readiness() is Readiness.NEED_INFO
    assert len(questions) >= 1


def test_required_solid_count_must_be_positive():
    with pytest.raises(ValidationError):
        CadSpecification(object_type="spacer", required_solid_count=0)
