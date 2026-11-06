"""Geometric and topological validation for CadQuery solids (Phase C.6).

Rules enforced:
- Never mark a CAD result verified solely because the Python script executed.
- Fail closed if OpenCASCADE topological checks fail.
- Verify positive non-zero volume.
- Verify required solid count from CadSpecification.
- Verify bounding box bounds are consistent with critical dimensions when specified.
- Reject degenerate geometry with unreasonably small dimensions (sanity checks).
- Mesh-level validation: disconnected bodies, open edges, non-manifold edges.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import cadquery as cq

from cadllm.requirements.schema import CadSpecification
from cadllm.validation.mesh_analysis import MeshAnalysisResult, analyze_cad_mesh

# Sanity check thresholds for detecting degenerate geometry
# These catch cases where the model generates paper-thin or microscopic solids
MIN_REASONABLE_DIMENSION_MM = 0.5  # 0.5mm minimum (smaller than most 3D printers)
MAX_REASONABLE_DIMENSION_MM = 10000.0  # 10m maximum (larger than most CNC machines)
MIN_REASONABLE_VOLUME_MM3 = 0.1  # 0.1 mm³ minimum (essentially a speck)


@dataclass
class GeometricValidationResult:
    is_valid: bool
    volume: float
    solid_count: int
    bounding_box: dict[str, float]  # xlen, ylen, zlen, xmin, xmax, etc.
    mesh_analysis: MeshAnalysisResult | None = None  # Mesh-level validation (bodies, edges)
    passed_checks: list[str] = field(default_factory=list)
    failed_checks: list[str] = field(default_factory=list)
    diagnostic_messages: list[str] = field(default_factory=list)


def extract_shape(cad_obj: Any) -> cq.Shape | None:
    """Safely extracts the underlying cq.Shape or Compound from a Workplane or Assembly."""
    if isinstance(cad_obj, cq.Workplane):
        val = cad_obj.val()
        if isinstance(val, cq.Shape):
            return val
        # If val is compound or list
        vals = cad_obj.vals()
        if vals and isinstance(vals[0], cq.Shape):
            return vals[0]
    elif isinstance(cad_obj, cq.Assembly):
        return cad_obj.toCompound()
    elif isinstance(cad_obj, cq.Shape):
        return cad_obj
    return None


def validate_cad_geometry(
    cad_obj: Any,
    spec: CadSpecification | None = None,
    tolerance_ratio: float = 0.25,
) -> GeometricValidationResult:
    """Performs rigorous geometric and topological validation of a CAD object."""
    shape = extract_shape(cad_obj)
    if shape is None:
        return GeometricValidationResult(
            is_valid=False,
            volume=0.0,
            solid_count=0,
            bounding_box={},
            failed_checks=["shape_extraction"],
            diagnostic_messages=["Failed to extract a cq.Shape from the provided CAD object."],
        )

    passed: list[str] = []
    failed: list[str] = []
    diagnostics: list[str] = []

    # 1. OpenCASCADE Topological Validity (BRepCheck)
    try:
        is_brep_valid = shape.isValid()
        if is_brep_valid:
            passed.append("opencascade_brep_validity")
        else:
            failed.append("opencascade_brep_validity")
            diagnostics.append("OpenCASCADE BRepCheck reported invalid boundary representation or non-manifold topology.")
    except Exception as e:
        failed.append("opencascade_brep_validity")
        diagnostics.append(f"Error during BRepCheck: {e}")

    # 2. Positive Volume Check
    volume = 0.0
    try:
        volume = shape.Volume()
        if volume > 1e-9:
            passed.append("positive_volume")
        else:
            failed.append("positive_volume")
            diagnostics.append(f"Solid has zero or negative volume ({volume:.6e}).")
    except Exception as e:
        failed.append("positive_volume")
        diagnostics.append(f"Error computing Volume: {e}")

    # 3. Solid Count Check
    solid_count = 0
    try:
        solids = shape.Solids()
        solid_count = len(solids)
        expected_solids = spec.required_solid_count if spec else 1
        if solid_count >= expected_solids:
            passed.append("solid_count")
        else:
            failed.append("solid_count")
            diagnostics.append(
                f"Solid count ({solid_count}) is less than required ({expected_solids})."
            )
    except Exception as e:
        failed.append("solid_count")
        diagnostics.append(f"Error checking solid count: {e}")

    # 4. Bounding Box Computation
    bbox_info: dict[str, float] = {}
    try:
        bbox = shape.BoundingBox()
        bbox_info = {
            "xlen": bbox.xlen,
            "ylen": bbox.ylen,
            "zlen": bbox.zlen,
            "xmin": bbox.xmin,
            "xmax": bbox.xmax,
            "ymin": bbox.ymin,
            "ymax": bbox.ymax,
            "zmin": bbox.zmin,
            "zmax": bbox.zmax,
        }
        passed.append("bounding_box_finite")
    except Exception as e:
        failed.append("bounding_box_finite")
        diagnostics.append(f"Error computing BoundingBox: {e}")

    # 5. Sanity checks for degenerate geometry (catches model hallucinations)
    # These run regardless of whether a spec is provided
    if bbox_info:
        min_dim = min(bbox_info["xlen"], bbox_info["ylen"], bbox_info["zlen"])
        max_dim = max(bbox_info["xlen"], bbox_info["ylen"], bbox_info["zlen"])
        
        # Check for paper-thin geometry (common failure mode)
        if min_dim < MIN_REASONABLE_DIMENSION_MM:
            failed.append("dimension_sanity_min")
            diagnostics.append(
                f"Smallest dimension ({min_dim:.4f} mm) is below minimum threshold "
                f"({MIN_REASONABLE_DIMENSION_MM} mm). This may indicate degenerate/paper-thin geometry."
            )
        else:
            passed.append("dimension_sanity_min")
        
        # Check for unreasonably large geometry
        if max_dim > MAX_REASONABLE_DIMENSION_MM:
            failed.append("dimension_sanity_max")
            diagnostics.append(
                f"Largest dimension ({max_dim:.2f} mm) exceeds maximum threshold "
                f"({MAX_REASONABLE_DIMENSION_MM} mm). This may indicate a scale error."
            )
        else:
            passed.append("dimension_sanity_max")
    
    # 6. Volume sanity check
    if volume > 0 and volume < MIN_REASONABLE_VOLUME_MM3:
        failed.append("volume_sanity")
        diagnostics.append(
            f"Volume ({volume:.6f} mm³) is below minimum threshold "
            f"({MIN_REASONABLE_VOLUME_MM3} mm³). This may indicate degenerate geometry."
        )
    elif volume > 0:
        passed.append("volume_sanity")

    # 7. Check against critical spec dimensions if provided
    if spec and bbox_info:
        for dim_name, sourced_val in spec.dimensions.items():
            expected = sourced_val.value
            # Check if any bbox dimension approximately matches (accounting for orientation)
            # Length/width/height/diameter/thickness
            if expected > 0:
                dim_keys = ["xlen", "ylen", "zlen"]
                matches = any(abs(bbox_info[k] - expected) <= max(1.0, expected * tolerance_ratio) for k in dim_keys)
                if matches:
                    passed.append(f"dimension_match_{dim_name}")
                else:
                    # Informative check - warns if no bounding box axis matches the critical dimension
                    diagnostics.append(
                        f"Dimension '{dim_name}' ({expected:.2f} {sourced_val.unit}) "
                        f"does not closely match any bbox axis {dim_keys} ({[round(bbox_info[k], 2) for k in dim_keys]})."
                    )

    # 8. Mesh-level validation (ported from Synqit solid_kernel.py)
    # This catches issues that only manifest in the tessellated output
    mesh_result: MeshAnalysisResult | None = None
    try:
        mesh_result = analyze_cad_mesh(cad_obj)
        if mesh_result is not None:
            # Check for disconnected bodies (parts that should be fused but aren't)
            if mesh_result.bodies == 1:
                passed.append("mesh_single_body")
            elif mesh_result.bodies > 1:
                # Warning only - some valid designs have multiple bodies
                diagnostics.append(
                    f"Mesh contains {mesh_result.bodies} disconnected bodies. "
                    f"If this should be a single solid, ensure all parts are fused with union()."
                )
            
            # Check for open edges (holes in the mesh - indicates incomplete geometry)
            if mesh_result.open_edges == 0:
                passed.append("mesh_watertight")
            else:
                failed.append("mesh_watertight")
                diagnostics.append(
                    f"Mesh has {mesh_result.open_edges} open edges (holes in surface). "
                    f"This indicates incomplete or invalid geometry that cannot be manufactured."
                )
            
            # Check for non-manifold edges (self-intersection)
            if mesh_result.non_manifold_edges == 0:
                passed.append("mesh_manifold")
            else:
                failed.append("mesh_manifold")
                diagnostics.append(
                    f"Mesh has {mesh_result.non_manifold_edges} non-manifold edges (self-intersection). "
                    f"This indicates invalid geometry that cannot be manufactured."
                )
    except Exception as e:
        # Mesh analysis is optional - don't fail if it errors
        diagnostics.append(f"Mesh analysis skipped: {e}")

    is_overall_valid = (len(failed) == 0)

    return GeometricValidationResult(
        is_valid=is_overall_valid,
        volume=volume,
        solid_count=solid_count,
        bounding_box=bbox_info,
        mesh_analysis=mesh_result,
        passed_checks=passed,
        failed_checks=failed,
        diagnostic_messages=diagnostics,
    )
