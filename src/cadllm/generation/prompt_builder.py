"""Prompt engineering and template builder for CadQuery code generation (Phase C.5).

Builds structured, unambiguous prompts from a validated CadSpecification,
guaranteeing that generated code reflects exact dimensions and follows
clean CadQuery conventions.
"""

from __future__ import annotations

from cadllm.requirements.schema import CadSpecification, Readiness


def build_cadquery_prompt(spec: CadSpecification) -> str:
    """Builds an LLM generation prompt strictly from validated requirements."""
    if spec.readiness() != Readiness.READY_FOR_GENERATION:
        raise ValueError(
            f"Cannot build generation prompt for specification with status {spec.readiness()}"
        )

    lines = [
        f"You are an expert CAD engineer. Generate clean, robust CadQuery Python code for a {spec.object_type}.",
        f"Units: {spec.units}",
        "",
        "Dimensions:",
    ]

    for k, sv in sorted(spec.dimensions.items()):
        lines.append(f"- {k}: {sv.value} {sv.unit}")

    if spec.holes:
        lines.append("")
        lines.append("Holes:")
        for i, h in enumerate(spec.holes, 1):
            pos_x, pos_y = h.position_xy_mm
            through_str = "through-hole" if h.through else f"depth={h.depth_mm.value} {h.depth_mm.unit}" if h.depth_mm else "blind hole"
            lines.append(
                f"- Hole {i}: diameter={h.diameter_mm.value} {h.diameter_mm.unit}, "
                f"position=({pos_x.value}, {pos_y.value}) {pos_x.unit}, {through_str}"
            )

    if spec.features:
        lines.append("")
        lines.append("Features:")
        for f in spec.features:
            lines.append(f"- {f}")

    if spec.material:
        lines.append(f"Material: {spec.material}")

    lines.extend([
        "",
        "Rules:",
        "1. Start with `import cadquery as cq`.",
        "2. Build valid 3D geometry using cq.Workplane.",
        "3. Assign the final 3D solid or assembly to a variable named `result`.",
        "4. Do NOT call cq.exporters.export().",
        "5. Output valid Python code only.",
    ])

    return "\n".join(lines)
