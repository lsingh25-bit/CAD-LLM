"""Mesh-level validation for STL files.

This module provides mesh analysis capabilities that complement B-Rep validation
in geometric.py. While B-Rep validation checks OpenCASCADE kernel validity, mesh
analysis catches issues that manifest in the tessellated output:

- Disconnected bodies (parts that should be fused but aren't)
- Open edges (holes in the mesh surface)
- Non-manifold edges (self-intersecting geometry)

These checks are critical for catching model hallucinations where generated
code produces syntactically valid but geometrically flawed geometry.
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from typing import Any


@dataclass
class MeshAnalysisResult:
    """Results from analyzing an STL mesh."""
    triangles: int
    bodies: int  # Disconnected body count (1 = single solid, >1 = disconnected parts)
    bbox_mm: dict[str, float]  # {"x": width, "y": depth, "z": height}
    min_mm: dict[str, float]  # {"x": xmin, "y": ymin, "z": zmin}
    open_edges: int  # Edges with only 1 triangle (holes in mesh)
    non_manifold_edges: int  # Edges with >2 triangles (self-intersection)
    
    @property
    def is_watertight(self) -> bool:
        """A watertight mesh has no open edges."""
        return self.open_edges == 0
    
    @property
    def is_manifold(self) -> bool:
        """A manifold mesh has no non-manifold edges."""
        return self.non_manifold_edges == 0
    
    @property
    def is_single_body(self) -> bool:
        """True if the mesh is a single connected solid."""
        return self.bodies == 1
    
    @property
    def is_valid_for_manufacturing(self) -> bool:
        """A mesh suitable for 3D printing or CNC must be watertight and manifold."""
        return self.is_watertight and self.is_manifold


def measure_stl(data: bytes) -> MeshAnalysisResult:
    """Analyzes a binary STL file and returns mesh statistics.
    
    This function performs three key analyses:
    1. Bounding box computation from vertex positions
    2. Disconnected body detection using union-find on shared vertices
    3. Edge manifold analysis (open edges = holes, non-manifold = self-intersection)
    
    Algorithm ported from Synqit solid_kernel.py measure_stl().
    
    Args:
        data: Binary STL file contents
        
    Returns:
        MeshAnalysisResult with triangle count, body count, bbox, and edge analysis
    """
    # Binary STL format:
    # - 80 bytes header
    # - 4 bytes: number of triangles (uint32 little-endian)
    # - For each triangle (50 bytes):
    #   - 12 bytes: normal vector (3 floats)
    #   - 36 bytes: 3 vertices (9 floats)
    #   - 2 bytes: attribute byte count
    
    if len(data) < 84:
        return MeshAnalysisResult(
            triangles=0, bodies=0,
            bbox_mm={"x": 0, "y": 0, "z": 0},
            min_mm={"x": 0, "y": 0, "z": 0},
            open_edges=0, non_manifold_edges=0
        )
    
    n = struct.unpack_from("<I", data, 80)[0]
    
    # Union-find for connected component detection
    parent: dict[tuple[int, int, int], tuple[int, int, int]] = {}
    # Edge count for manifold analysis
    edges: dict[tuple[tuple[int, int, int], tuple[int, int, int]], int] = {}
    
    # Bounding box tracking
    lo = [math.inf, math.inf, math.inf]
    hi = [-math.inf, -math.inf, -math.inf]
    
    def find(a: tuple[int, int, int]) -> tuple[int, int, int]:
        """Union-find with path compression."""
        while parent[a] != a:
            parent[a] = parent[parent[a]]  # Path compression
            a = parent[a]
        return a
    
    for i in range(n):
        # Each triangle record is 50 bytes, starting at offset 84
        # Skip 12 bytes of normal vector, read 3 vertices
        o = 84 + i * 50 + 12
        keys: list[tuple[int, int, int]] = []
        
        for k in range(3):
            # Read vertex (3 floats, 12 bytes)
            p = struct.unpack_from("<3f", data, o + k * 12)
            
            # Update bounding box
            for ax in range(3):
                lo[ax] = min(lo[ax], p[ax])
                hi[ax] = max(hi[ax], p[ax])
            
            # Quantize vertex to integer key (micron precision)
            # This handles floating-point comparison issues
            key = (round(p[0] * 1000), round(p[1] * 1000), round(p[2] * 1000))
            parent.setdefault(key, key)
            keys.append(key)
        
        # Skip degenerate triangles (two corners on same point)
        # This happens at sphere poles and causes false edge counts
        if keys[0] == keys[1] or keys[1] == keys[2] or keys[2] == keys[0]:
            continue
        
        # Process edges and union vertices
        for a, b in ((keys[0], keys[1]), (keys[1], keys[2]), (keys[2], keys[0])):
            # Union the two vertices (they're connected)
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[ra] = rb
            
            # Count edge occurrences (canonical ordering)
            e = (a, b) if a <= b else (b, a)
            edges[e] = edges.get(e, 0) + 1
    
    if not n:
        return MeshAnalysisResult(
            triangles=0, bodies=0,
            bbox_mm={"x": 0, "y": 0, "z": 0},
            min_mm={"x": 0, "y": 0, "z": 0},
            open_edges=0, non_manifold_edges=0
        )
    
    # Count connected components (bodies)
    roots = {find(k) for k in parent}
    
    # Round to 2 decimal places for readability
    r2 = lambda v: round(v, 2)
    
    return MeshAnalysisResult(
        triangles=n,
        bodies=len(roots),
        bbox_mm={"x": r2(hi[0] - lo[0]), "y": r2(hi[1] - lo[1]), "z": r2(hi[2] - lo[2])},
        min_mm={"x": r2(lo[0]), "y": r2(lo[1]), "z": r2(lo[2])},
        open_edges=sum(1 for c in edges.values() if c == 1),
        non_manifold_edges=sum(1 for c in edges.values() if c > 2),
    )


def analyze_cad_mesh(cad_obj: Any, tolerance: float = 0.1, angular_tolerance: float = 0.2) -> MeshAnalysisResult | None:
    """Exports a CadQuery object to STL and analyzes the mesh.
    
    Args:
        cad_obj: CadQuery Workplane, Shape, or Assembly
        tolerance: Linear tolerance for tessellation (mm)
        angular_tolerance: Angular tolerance for tessellation (radians)
        
    Returns:
        MeshAnalysisResult or None if export fails
    """
    import tempfile
    from pathlib import Path
    
    try:
        import cadquery as cq
    except ImportError:
        return None
    
    # Extract shape from various CadQuery types
    if isinstance(cad_obj, cq.Workplane):
        shape = cad_obj.val()
        if not isinstance(shape, cq.Shape):
            vals = cad_obj.vals()
            if vals and isinstance(vals[0], cq.Shape):
                shape = vals[0]
            else:
                return None
    elif isinstance(cad_obj, cq.Assembly):
        shape = cad_obj.toCompound()
    elif isinstance(cad_obj, cq.Shape):
        shape = cad_obj
    else:
        return None
    
    # Export to temporary STL file
    with tempfile.NamedTemporaryFile(suffix=".stl", delete=False) as f:
        tmp_path = Path(f.name)
    
    try:
        # Use CadQuery's exporter with specified tolerances
        cq.exporters.export(
            cq.Workplane("XY").newObject([shape]),
            str(tmp_path),
            exportType="STL",
            tolerance=tolerance,
            angularTolerance=angular_tolerance,
        )
        
        # Read and analyze the STL
        stl_data = tmp_path.read_bytes()
        return measure_stl(stl_data)
        
    except Exception:
        return None
    finally:
        # Clean up temp file
        try:
            tmp_path.unlink()
        except Exception:
            pass
