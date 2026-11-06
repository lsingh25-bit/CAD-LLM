import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import pytest

from cadllm.requirements import CadSpecification, HoleSpec, Readiness, SourcedValue, SourceType, Contradiction
from cadllm.pipeline import run_cad_pipeline


def _val(v: float, unit: str = "mm") -> SourcedValue:
    return SourcedValue(value=v, unit=unit, source_type=SourceType.USER_STATED)


def test_pipeline_stops_when_missing_critical_dimensions():
    # Incomplete bracket: missing leg lengths and plate thickness
    spec = CadSpecification(object_type="bracket")

    result = run_cad_pipeline(spec)

    assert result.status is Readiness.NEED_INFO
    assert len(result.questions) >= 3
    assert any("plate thickness" in q for q in result.questions)
    assert result.cad_code is None
    assert result.export_result is None


def test_pipeline_stops_on_contradiction():
    spec = CadSpecification(
        object_type="spacer",
        dimensions={
            "outer_diameter": _val(12),
            "inner_diameter": _val(6),
            "height": _val(10),
        },
        contradictions=[
            Contradiction(
                field="outer_diameter",
                description="User says 12mm, drawing title block specifies 15mm",
                candidate_values=["12mm", "15mm"],
            )
        ],
    )

    result = run_cad_pipeline(spec)

    assert result.status is Readiness.VALIDATION_FAILED
    assert "unresolved contradictions" in (result.error_message or "")
    assert result.cad_code is None
    assert result.export_result is None


def test_pipeline_executes_validates_and_exports_when_ready():
    spec = CadSpecification(
        object_type="spacer",
        dimensions={
            "outer_diameter": _val(20),
            "inner_diameter": _val(10),
            "height": _val(15),
        },
    )

    valid_cadquery_code = """
import cadquery as cq

result = (
    cq.Workplane("XY")
    .circle(10.0)      # radius = 20 / 2
    .circle(5.0)       # inner radius = 10 / 2
    .extrude(15.0)     # height
)
"""

    with tempfile.TemporaryDirectory() as tmpdir:
        result = run_cad_pipeline(
            spec=spec,
            code_provider=valid_cadquery_code,
            export_id="spacer_test_01",
            output_root=tmpdir,
        )

        assert result.status is Readiness.VERIFIED_WITHIN_CHECKED_SCOPE
        assert result.export_result is not None
        assert result.export_result.validation_passed
        assert Path(result.export_result.step_path).exists()
        assert Path(result.export_result.stl_path).exists()
        assert Path(result.export_result.metadata_path).exists()
        assert result.validation_result.volume > 0


def test_pipeline_catches_runtime_code_errors():
    spec = CadSpecification(
        object_type="shaft",
        dimensions={"diameter": _val(10), "length": _val(50)},
    )

    broken_code = """
import cadquery as cq
# Calling a non-existent method to trigger runtime exception
result = cq.Workplane("XY").non_existent_method(10).extrude(50)
"""

    result = run_cad_pipeline(spec, code_provider=broken_code)

    assert result.status is Readiness.VALIDATION_FAILED
    assert "Code execution failed" in (result.error_message or "")
    assert result.export_result is None
