"""End-to-end pipeline orchestrator for Text-to-CadQuery (Phase C.5).

Safeguards strictly enforced:
1. Never invent missing critical dimensions or silently resolve conflicting requirements.
2. If readiness != READY_FOR_GENERATION, stop immediately and return focused clarification questions.
3. Controlled sandbox execution with AST safety inspection.
4. Geometric validation through OpenCASCADE before marking verified.
5. Never mark verified solely because Python executed without errors.
6. Export STEP, STL, code snapshot, and metadata.
"""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass
from typing import Any, Callable

from cadllm.execution.runner import ExecutionResult, execute_cadquery_code
from cadllm.export.exporter import ExportResult, export_cad_model
from cadllm.generation.prompt_builder import build_cadquery_prompt
from cadllm.requirements.schema import CadSpecification, Readiness
from cadllm.requirements.validate import required_field_gate
from cadllm.validation.geometric import GeometricValidationResult, validate_cad_geometry


@dataclass
class PipelineResult:
    status: Readiness
    questions: list[str]
    spec: CadSpecification
    cad_code: str | None
    execution_result: ExecutionResult | None
    validation_result: GeometricValidationResult | None
    export_result: ExportResult | None
    error_message: str | None


def clean_markdown_code_fences(raw_text: str) -> str:
    """Extracts clean Python code from markdown code fences if present."""
    match = re.search(r"```(?:python)?\s*\n(.*?)\n```", raw_text, re.DOTALL)
    if match:
        return match.group(1).strip()
    return raw_text.strip()


def run_cad_pipeline(
    spec: CadSpecification,
    code_provider: Callable[[str], str] | str | None = None,
    export_id: str | None = None,
    output_root: str = "outputs",
) -> PipelineResult:
    """Executes the full requirement-to-CAD pipeline with fail-closed safety gates."""
    # 1. Evaluate requirement validation gate
    questions = required_field_gate(spec)
    readiness = spec.readiness()

    if readiness is Readiness.NEED_INFO:
        return PipelineResult(
            status=readiness,
            questions=questions,
            spec=spec,
            cad_code=None,
            execution_result=None,
            validation_result=None,
            export_result=None,
            error_message="Missing required critical dimensions. Clarification required.",
        )

    if readiness is Readiness.VALIDATION_FAILED:
        contradiction_msgs = [f"{c.field}: {c.description}" for c in spec.contradictions]
        return PipelineResult(
            status=readiness,
            questions=[],
            spec=spec,
            cad_code=None,
            execution_result=None,
            validation_result=None,
            export_result=None,
            error_message=f"Specification has unresolved contradictions: {'; '.join(contradiction_msgs)}",
        )

    # 2. Build structured generation prompt
    prompt = build_cadquery_prompt(spec)

    # 3. Obtain CadQuery code
    raw_code: str = ""
    if callable(code_provider):
        raw_code = code_provider(prompt)
    elif isinstance(code_provider, str):
        raw_code = code_provider
    else:
        return PipelineResult(
            status=Readiness.READY_FOR_GENERATION,
            questions=[],
            spec=spec,
            cad_code=None,
            execution_result=None,
            validation_result=None,
            export_result=None,
            error_message="Specification is ready for generation, but no code provider was supplied.",
        )

    clean_code = clean_markdown_code_fences(raw_code)

    # 4. Controlled AST & execution
    exec_res = execute_cadquery_code(clean_code)
    if not exec_res.success:
        return PipelineResult(
            status=Readiness.VALIDATION_FAILED,
            questions=[],
            spec=spec,
            cad_code=clean_code,
            execution_result=exec_res,
            validation_result=None,
            export_result=None,
            error_message=f"Code execution failed ({exec_res.error_type}): {exec_res.error_message}",
        )

    # 5. Geometric and topological validation
    geom_res = validate_cad_geometry(exec_res.cad_object, spec=spec)
    if not geom_res.is_valid:
        return PipelineResult(
            status=Readiness.VALIDATION_FAILED,
            questions=[],
            spec=spec,
            cad_code=clean_code,
            execution_result=exec_res,
            validation_result=geom_res,
            export_result=None,
            error_message=f"Geometric validation failed: {'; '.join(geom_res.diagnostic_messages)}",
        )

    # 6. Controlled export to STEP / STL
    item_id = export_id or f"{spec.object_type}_{uuid.uuid4().hex[:8]}"
    exp_res = export_cad_model(
        cad_obj=exec_res.cad_object,
        export_id=item_id,
        raw_code=clean_code,
        validation_result=geom_res,
        output_root=output_root,
        spec_summary=spec.model_dump(),
    )

    return PipelineResult(
        status=Readiness.VERIFIED_WITHIN_CHECKED_SCOPE,
        questions=[],
        spec=spec,
        cad_code=clean_code,
        execution_result=exec_res,
        validation_result=geom_res,
        export_result=exp_res,
        error_message=None,
    )
