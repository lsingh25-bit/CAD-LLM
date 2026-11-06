"""Structured CAD requirements specification (Phase 4).

Pure Python / Pydantic. No CadQuery, no MLX, no network access needed, so
this is implemented and unit-tested for real rather than left as a stub.

This module defines the *contract* the rest of the pipeline is built around:
free-text engineering requests get turned into one of these before any code
generation happens, and generation is gated on `readiness == READY_FOR_GENERATION`.
"""

from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field, field_validator


class SourceType(str, Enum):
    USER_STATED = "user_stated"
    DATASHEET = "datasheet"
    CALCULATED = "calculated"
    APPROVED_ASSUMPTION = "approved_assumption"


class Readiness(str, Enum):
    NEED_INFO = "NEED_INFO"
    READY_FOR_GENERATION = "READY_FOR_GENERATION"
    VALIDATION_FAILED = "VALIDATION_FAILED"
    VERIFIED_WITHIN_CHECKED_SCOPE = "VERIFIED_WITHIN_CHECKED_SCOPE"


class SourcedValue(BaseModel):
    """A single value with provenance, per rule 4 of the project brief."""

    value: float
    unit: str
    source_type: SourceType
    source_detail: str | None = Field(
        default=None,
        description="Document name/page/table, or the user's own words, etc.",
    )


class HoleSpec(BaseModel):
    diameter_mm: SourcedValue
    position_xy_mm: tuple[SourcedValue, SourcedValue]
    through: bool = True
    depth_mm: SourcedValue | None = None


class Contradiction(BaseModel):
    field: str
    description: str
    candidate_values: list[str]


class CadSpecification(BaseModel):
    """The structured spec a requirement extractor must produce.

    `readiness` is derived (see `evaluate_readiness`), never set by hand,
    so a caller can't accidentally mark something READY_FOR_GENERATION
    while required fields are still missing.
    """

    object_type: str
    units: Literal["mm", "in"] = "mm"
    dimensions: dict[str, SourcedValue] = Field(default_factory=dict)
    features: list[str] = Field(default_factory=list)
    holes: list[HoleSpec] = Field(default_factory=list)
    relationships: list[str] = Field(default_factory=list)
    required_solid_count: int = 1
    material: str | None = None
    tolerances: dict[str, SourcedValue] = Field(default_factory=dict)
    missing_required_fields: list[str] = Field(default_factory=list)
    contradictions: list[Contradiction] = Field(default_factory=list)
    approved_assumptions: list[str] = Field(default_factory=list)

    @field_validator("required_solid_count")
    @classmethod
    def _positive_solid_count(cls, v: int) -> int:
        if v < 1:
            raise ValueError("required_solid_count must be >= 1")
        return v

    def readiness(self) -> Readiness:
        """Confidence/assumptions can never override missing required
        fields or unresolved contradictions (rule: 'Confidence scores
        cannot override missing critical fields.')."""
        if self.contradictions:
            return Readiness.VALIDATION_FAILED
        if self.missing_required_fields:
            return Readiness.NEED_INFO
        return Readiness.READY_FOR_GENERATION
