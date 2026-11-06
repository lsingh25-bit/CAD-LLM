"""Deterministic required-field validation gate (Phase 4).

Different part families require different mandatory fields before a
CadQuery generation attempt is allowed. This is deliberately a small,
explicit table rather than something the LLM decides at runtime — the
brief is explicit that "a generic request for 'a bracket' is not enough
to invent these dimensions," and that required-field validation must be
deterministic, not confidence-based.

Add new families by adding an entry to REQUIRED_FIELDS_BY_FAMILY; keep each
family's list to functional/fit-determining fields only (not cosmetic
choices) per the brief's instruction to separate the two.
"""

from __future__ import annotations

from .schema import CadSpecification

# object_type -> required top-level dimension keys (in `spec.dimensions`)
# plus whether at least one hole spec is required.
REQUIRED_FIELDS_BY_FAMILY: dict[str, dict] = {
    "bracket": {
        "dimensions": ["plate_thickness", "leg_length_a", "leg_length_b"],
        "requires_holes": True,
    },
    "spacer": {
        "dimensions": ["outer_diameter", "inner_diameter", "height"],
        "requires_holes": False,
    },
    "flange": {
        "dimensions": ["outer_diameter", "bolt_circle_diameter", "thickness"],
        "requires_holes": True,
    },
    "shaft": {
        "dimensions": ["diameter", "length"],
        "requires_holes": False,
    },
    "enclosure": {
        "dimensions": ["length", "width", "height", "wall_thickness"],
        "requires_holes": False,
    },
}

QUESTION_TEMPLATES: dict[str, str] = {
    "plate_thickness": "What plate thickness should the bracket use?",
    "leg_length_a": "What is the length of the bracket's first leg?",
    "leg_length_b": "What is the length of the bracket's second leg?",
    "outer_diameter": "What is the required outer diameter?",
    "inner_diameter": "What is the required inner (bore) diameter?",
    "bolt_circle_diameter": "What bolt circle diameter should the flange use?",
    "height": "What overall height is required?",
    "diameter": "What diameter is required?",
    "length": "What overall length is required?",
    "width": "What overall width is required?",
    "wall_thickness": "What wall thickness should be used?",
    "thickness": "What thickness should be used?",
}
HOLE_QUESTION = (
    "What are the mounting-hole diameters and center-to-center distances?"
)


def required_field_gate(spec: CadSpecification) -> list[str]:
    """Return the list of focused clarification questions for missing,
    *functionally required* fields. Mutates spec.missing_required_fields
    in place (so spec.readiness() reflects the result) and returns the
    human-readable questions to ask, in a stable order.

    Unknown object_type families are NOT auto-approved: unrecognized
    families fall back to requiring at least one dimension, since
    inventing zero requirements for an unmodeled family would silently
    violate rule 1 (never invent missing critical dimensions).
    """
    family = REQUIRED_FIELDS_BY_FAMILY.get(spec.object_type)
    missing: list[str] = []
    questions: list[str] = []

    if family is None:
        if not spec.dimensions:
            missing.append("dimensions")
            questions.append(
                f"What overall dimensions should the {spec.object_type} have?"
            )
        spec.missing_required_fields = missing
        return questions

    for key in family["dimensions"]:
        if key not in spec.dimensions:
            missing.append(key)
            questions.append(QUESTION_TEMPLATES.get(key, f"What {key} is required?"))

    if family["requires_holes"] and not spec.holes:
        missing.append("holes")
        questions.append(HOLE_QUESTION)

    spec.missing_required_fields = missing
    return questions
