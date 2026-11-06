import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import pytest
import cadquery as cq

from cadllm.execution import execute_cadquery_code, sanitize_and_check_code
from cadllm.validation import validate_cad_geometry
from cadllm.export import export_cad_model
from cadllm.requirements import CadSpecification, SourcedValue, SourceType


def _val(v: float, unit: str = "mm") -> SourcedValue:
    return SourcedValue(value=v, unit=unit, source_type=SourceType.USER_STATED)


def test_ast_blocks_forbidden_imports():
    malicious_code = """
import os
import cadquery as cq
result = cq.Workplane('XY').box(10, 10, 10)
"""
    sanitized, errors = sanitize_and_check_code(malicious_code)
    assert any("Forbidden import: os" in err for err in errors)

    res = execute_cadquery_code(malicious_code)
    assert not res.success
    assert res.error_type == "SecurityValidationError"
    assert "Forbidden import: os" in res.error_message


def test_ast_blocks_eval():
    code = """
import cadquery as cq
eval("print('hack')")
result = cq.Workplane('XY').box(10, 10, 10)
"""
    sanitized, errors = sanitize_and_check_code(code)
    assert any("Forbidden call: eval()" in err for err in errors)


def test_ast_strips_hardcoded_export_calls():
    code = """
import cadquery as cq
result = cq.Workplane("XY").box(10, 20, 30)
cq.exporters.export(result, "/tmp/rogue_write.stl")
"""
    sanitized, errors = sanitize_and_check_code(code)
    assert errors == []
    assert "cq.exporters.export" not in sanitized

    res = execute_cadquery_code(code)
    assert res.success
    assert res.cad_object is not None


def test_geometric_validation_on_valid_box():
    box = cq.Workplane("XY").box(10, 20, 30)
    spec = CadSpecification(
        object_type="bracket",
        dimensions={"plate_thickness": _val(10), "leg_length_a": _val(20), "leg_length_b": _val(30)},
    )
    val_res = validate_cad_geometry(box, spec=spec)
    assert val_res.is_valid
    assert "opencascade_brep_validity" in val_res.passed_checks
    assert "positive_volume" in val_res.passed_checks
    assert val_res.volume > 0
    assert abs(val_res.volume - 6000.0) < 1e-3
    assert val_res.bounding_box["xlen"] == 10.0
    assert val_res.bounding_box["ylen"] == 20.0
    assert val_res.bounding_box["zlen"] == 30.0


def test_export_pipeline_generates_step_stl_metadata():
    box = cq.Workplane("XY").box(10, 20, 30)
    val_res = validate_cad_geometry(box)

    with tempfile.TemporaryDirectory() as tmpdir:
        exp_res = export_cad_model(
            cad_obj=box,
            export_id="test_box_001",
            raw_code="result = cq.Workplane('XY').box(10, 20, 30)",
            validation_result=val_res,
            output_root=tmpdir,
        )

        assert exp_res.validation_passed
        assert Path(exp_res.step_path).exists()
        assert Path(exp_res.stl_path).exists()
        assert Path(exp_res.code_path).exists()
        assert Path(exp_res.metadata_path).exists()
        assert exp_res.step_size_bytes > 0
        assert exp_res.stl_size_bytes > 0


# ============================================================================
# Sanity Check Tests (Regression tests for wheel failure - Issue #wheel_20261022)
# ============================================================================

def test_sanity_check_rejects_paper_thin_geometry():
    """Regression test: Validator must reject paper-thin geometry like the wheel failure.
    
    The champion adapter generated a 0.08mm thick disc when asked for a 20mm wheel.
    This test ensures such degenerate geometry is now rejected.
    """
    # Create a paper-thin disc (similar to the failed wheel output)
    paper_thin = cq.Workplane("XY").circle(18).extrude(0.08)  # 0.08mm height
    
    val_res = validate_cad_geometry(paper_thin, spec=None)
    
    # Should fail the dimension sanity check
    assert not val_res.is_valid, "Paper-thin geometry should be rejected"
    assert "dimension_sanity_min" in val_res.failed_checks
    assert any("below minimum threshold" in msg for msg in val_res.diagnostic_messages)


def test_sanity_check_accepts_reasonable_geometry():
    """Ensure sanity checks don't reject valid geometry."""
    # Create a reasonable wheel-like shape
    reasonable_wheel = cq.Workplane("XY").circle(30).extrude(20)  # 60mm OD, 20mm height
    
    val_res = validate_cad_geometry(reasonable_wheel, spec=None)
    
    assert val_res.is_valid, f"Reasonable geometry should pass: {val_res.failed_checks}"
    assert "dimension_sanity_min" in val_res.passed_checks
    assert "dimension_sanity_max" in val_res.passed_checks
    assert "volume_sanity" in val_res.passed_checks


def test_sanity_check_rejects_microscopic_volume():
    """Ensure extremely small volumes are rejected."""
    # Create a tiny speck
    speck = cq.Workplane("XY").box(0.1, 0.1, 0.1)  # 0.001 mm³
    
    val_res = validate_cad_geometry(speck, spec=None)
    
    # Should fail the dimension sanity check (0.1mm < 0.5mm threshold)
    assert not val_res.is_valid
    assert "dimension_sanity_min" in val_res.failed_checks


def test_sanity_check_boundary_conditions():
    """Test geometry at the boundary of sanity thresholds."""
    # Just above minimum threshold (0.5mm)
    borderline_valid = cq.Workplane("XY").box(10, 10, 0.6)  # 0.6mm > 0.5mm threshold
    
    val_res = validate_cad_geometry(borderline_valid, spec=None)
    
    assert val_res.is_valid, f"Borderline geometry should pass: {val_res.failed_checks}"
    assert "dimension_sanity_min" in val_res.passed_checks


# ============================================================================
# Mesh Analysis Tests (Ported from Synqit solid_kernel.py)
# ============================================================================

def test_mesh_analysis_single_body():
    """Test that a single solid is detected as one body."""
    box = cq.Workplane("XY").box(10, 20, 30)
    
    val_res = validate_cad_geometry(box, spec=None)
    
    assert val_res.mesh_analysis is not None, "Mesh analysis should be performed"
    assert val_res.mesh_analysis.bodies == 1, "Single box should be one body"
    assert val_res.mesh_analysis.is_single_body
    assert "mesh_single_body" in val_res.passed_checks


def test_mesh_analysis_watertight():
    """Test that a valid solid has no open edges."""
    sphere = cq.Workplane("XY").sphere(10)
    
    val_res = validate_cad_geometry(sphere, spec=None)
    
    assert val_res.mesh_analysis is not None
    assert val_res.mesh_analysis.open_edges == 0, "Sphere should be watertight"
    assert val_res.mesh_analysis.is_watertight
    assert "mesh_watertight" in val_res.passed_checks


def test_mesh_analysis_manifold():
    """Test that a valid solid has no non-manifold edges."""
    cylinder = cq.Workplane("XY").cylinder(20, 10)
    
    val_res = validate_cad_geometry(cylinder, spec=None)
    
    assert val_res.mesh_analysis is not None
    assert val_res.mesh_analysis.non_manifold_edges == 0, "Cylinder should be manifold"
    assert val_res.mesh_analysis.is_manifold
    assert "mesh_manifold" in val_res.passed_checks


def test_mesh_analysis_bounding_box():
    """Test that mesh bounding box matches expected dimensions."""
    box = cq.Workplane("XY").box(10, 20, 30)
    
    val_res = validate_cad_geometry(box, spec=None)
    
    assert val_res.mesh_analysis is not None
    bbox = val_res.mesh_analysis.bbox_mm
    # Allow small tolerance for tessellation
    assert abs(bbox["x"] - 10) < 0.5, f"X dimension should be ~10, got {bbox['x']}"
    assert abs(bbox["y"] - 20) < 0.5, f"Y dimension should be ~20, got {bbox['y']}"
    assert abs(bbox["z"] - 30) < 0.5, f"Z dimension should be ~30, got {bbox['z']}"


def test_mesh_analysis_valid_for_manufacturing():
    """Test the combined manufacturing validity check."""
    # A simple box should be valid for manufacturing
    box = cq.Workplane("XY").box(50, 50, 50)
    
    val_res = validate_cad_geometry(box, spec=None)
    
    assert val_res.mesh_analysis is not None
    assert val_res.mesh_analysis.is_valid_for_manufacturing, \
        "Simple box should be valid for manufacturing"


# ============================================================================
# Truncated/Incomplete Code Detection Tests
# ============================================================================

def test_truncated_code_unbalanced_parens():
    """Test that truncated code with unbalanced parentheses is detected."""
    # This simulates code truncated mid-expression (like the wheel_60x20 failure)
    truncated_code = """
import cadquery as cq
spokes = (
    cq.Workplane("XY")
    .circle(10)
    .extrude(5)
    .faces(">Z")
    .workplane()
"""
    res = execute_cadquery_code(truncated_code)
    assert not res.success
    assert res.error_type == "SecurityValidationError"
    assert "SyntaxError" in res.error_message


def test_truncated_code_missing_result():
    """Test that code without explicit 'result' variable still finds CadQuery objects.
    
    The execution runner is smart enough to find CadQuery objects even without
    explicit 'result' assignment. This test documents that behavior.
    """
    # Code that parses but doesn't assign to 'result' explicitly
    incomplete_code = """
import cadquery as cq
box = cq.Workplane("XY").box(10, 10, 10)
"""
    res = execute_cadquery_code(incomplete_code)
    # The runner finds the 'box' variable as a CadQuery object
    assert res.success
    # The runner extracts the CadQuery object even without 'result' assignment
    assert res.cad_object is not None


def test_complete_code_with_result():
    """Test that complete code with result assignment succeeds."""
    complete_code = """
import cadquery as cq
result = cq.Workplane("XY").box(10, 10, 10)
"""
    res = execute_cadquery_code(complete_code)
    assert res.success
    assert res.cad_object is not None
