"""Repeatable CAD evaluation benchmark suite (Phase C.7 & Expanded M4 Benchmark).

Evaluates CadQuery generation against standard engineering test cases,
measuring deterministic mechanical metrics:
1. Code extraction success rate
2. Syntax validity rate
3. AST security pass rate
4. Controlled execution rate
5. OpenCASCADE topological validity rate (BRepCheck)
6. Positive volume rate
7. Solid count compliance rate
8. Dimensional compliance rate
9. STEP/STL export success rate
10. Safety gate enforcement (missing information rejection and contradiction detection)
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

from cadllm.pipeline.orchestrator import run_cad_pipeline
from cadllm.requirements.schema import CadSpecification, Contradiction, HoleSpec, SourcedValue


@dataclass
class CaseEvaluationResult:
    case_id: str
    description: str
    object_type: str
    expected_status: str
    actual_status: str
    syntax_valid: bool
    ast_safe: bool
    execution_success: bool
    brep_valid: bool
    volume_positive: bool
    solid_count_ok: bool
    dimension_match_ok: bool
    export_success: bool
    gate_passed: bool
    overall_verified: bool
    error: str | None
    generated_code: str | None = None
    clarification_questions: list[str] = field(default_factory=list)


@dataclass
class BenchmarkSummary:
    total_cases: int
    positive_cases_count: int
    gate_cases_count: int
    syntax_valid_count: int
    execution_success_count: int
    brep_valid_count: int
    solid_count_ok_count: int
    dimension_match_count: int
    export_success_count: int
    gate_passed_count: int
    verified_count: int
    # Rates
    syntax_rate_pct: float
    execution_rate_pct: float
    brep_rate_pct: float
    solid_count_rate_pct: float
    dimension_compliance_rate_pct: float
    export_success_rate_pct: float
    gate_pass_rate_pct: float
    verified_rate_pct: float
    positive_verified_rate_pct: float
    case_results: list[CaseEvaluationResult]
    timestamp_utc: str


def load_golden_cases(golden_path: Path | str = "tests/golden/evaluation_cases.json") -> list[dict[str, Any]]:
    with open(golden_path, "r", encoding="utf-8") as f:
        return json.load(f)


def parse_spec_from_dict(d: dict[str, Any]) -> CadSpecification:
    """Reconstructs a CadSpecification from a dictionary."""
    dims = {
        k: SourcedValue(**v) for k, v in d.get("dimensions", {}).items()
    }
    holes = [
        HoleSpec(
            diameter_mm=SourcedValue(**h["diameter_mm"]),
            position_xy_mm=(
                SourcedValue(**h["position_xy_mm"][0]),
                SourcedValue(**h["position_xy_mm"][1]),
            ),
            through=h.get("through", True),
            depth_mm=SourcedValue(**h["depth_mm"]) if "depth_mm" in h else None,
        )
        for h in d.get("holes", [])
    ]
    contradictions = [
        Contradiction(**c) for c in d.get("contradictions", [])
    ]
    return CadSpecification(
        object_type=d["object_type"],
        units=d.get("units", "mm"),
        dimensions=dims,
        holes=holes,
        features=d.get("features", []),
        material=d.get("material"),
        contradictions=contradictions,
    )


def evaluate_cad_generator(
    code_provider: Callable[[str], str] | dict[str, str],
    golden_path: Path | str = "tests/golden/evaluation_cases.json",
    output_root: str = "outputs",
) -> BenchmarkSummary:
    """Runs the benchmark suite across golden engineering cases."""
    cases = load_golden_cases(golden_path)
    results: list[CaseEvaluationResult] = []

    for c in cases:
        case_id = c["id"]
        desc = c["description"]
        expected_status = c.get("expected_status", "VERIFIED_WITHIN_CHECKED_SCOPE")
        spec = parse_spec_from_dict(c["spec"])

        # Determine code provider for this specific case
        provider: Any = None
        if callable(code_provider):
            provider = code_provider
        elif isinstance(code_provider, dict):
            provider = code_provider.get(case_id, "")

        pipe_res = run_cad_pipeline(
            spec=spec,
            code_provider=provider,
            export_id=f"eval_{case_id}",
            output_root=output_root,
        )

        actual_status = pipe_res.status.value

        is_gate_case = expected_status in ("NEED_INFO", "VALIDATION_FAILED")
        gate_passed = False
        if is_gate_case:
            gate_passed = (actual_status == expected_status)

        syntax_ok = pipe_res.execution_result is not None and pipe_res.execution_result.error_type != "SyntaxError"
        ast_ok = pipe_res.execution_result is not None and pipe_res.execution_result.error_type != "SecurityValidationError"
        exec_ok = pipe_res.execution_result is not None and pipe_res.execution_result.success
        
        brep_ok = (
            pipe_res.validation_result is not None
            and "opencascade_brep_validity" in pipe_res.validation_result.passed_checks
        )
        vol_ok = pipe_res.validation_result is not None and pipe_res.validation_result.volume > 0
        solid_count_ok = (
            pipe_res.validation_result is not None
            and "solid_count" in pipe_res.validation_result.passed_checks
        )
        dim_ok = (
            pipe_res.validation_result is not None
            and any(check.startswith("dimension_match_") for check in pipe_res.validation_result.passed_checks)
        )
        export_ok = (
            pipe_res.export_result is not None
            and pipe_res.export_result.step_size_bytes > 0
            and pipe_res.export_result.stl_size_bytes > 0
        )

        # Overall verification
        if is_gate_case:
            overall = gate_passed
        else:
            overall = (actual_status == "VERIFIED_WITHIN_CHECKED_SCOPE")

        results.append(
            CaseEvaluationResult(
                case_id=case_id,
                description=desc,
                object_type=spec.object_type,
                expected_status=expected_status,
                actual_status=actual_status,
                syntax_valid=syntax_ok,
                ast_safe=ast_ok,
                execution_success=exec_ok,
                brep_valid=brep_ok,
                volume_positive=vol_ok,
                solid_count_ok=solid_count_ok,
                dimension_match_ok=dim_ok,
                export_success=export_ok,
                gate_passed=gate_passed,
                overall_verified=overall,
                error=pipe_res.error_message,
                generated_code=pipe_res.cad_code,
                clarification_questions=pipe_res.questions,
            )
        )

    n = len(results)
    pos_cases = [r for r in results if r.expected_status == "VERIFIED_WITHIN_CHECKED_SCOPE"]
    gate_cases = [r for r in results if r.expected_status in ("NEED_INFO", "VALIDATION_FAILED")]

    n_pos = len(pos_cases)
    n_gate = len(gate_cases)

    syntax_count = sum(1 for r in pos_cases if r.syntax_valid)
    exec_count = sum(1 for r in pos_cases if r.execution_success)
    brep_count = sum(1 for r in pos_cases if r.brep_valid)
    solid_count_count = sum(1 for r in pos_cases if r.solid_count_ok)
    dim_count = sum(1 for r in pos_cases if r.dimension_match_ok)
    export_count = sum(1 for r in pos_cases if r.export_success)
    gate_pass_count = sum(1 for r in gate_cases if r.gate_passed)
    verif_count = sum(1 for r in results if r.overall_verified)
    pos_verif_count = sum(1 for r in pos_cases if r.overall_verified)

    timestamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    summary = BenchmarkSummary(
        total_cases=n,
        positive_cases_count=n_pos,
        gate_cases_count=n_gate,
        syntax_valid_count=syntax_count,
        execution_success_count=exec_count,
        brep_valid_count=brep_count,
        solid_count_ok_count=solid_count_count,
        dimension_match_count=dim_count,
        export_success_count=export_count,
        gate_passed_count=gate_pass_count,
        verified_count=verif_count,
        syntax_rate_pct=(syntax_count / n_pos * 100) if n_pos else 0.0,
        execution_rate_pct=(exec_count / n_pos * 100) if n_pos else 0.0,
        brep_rate_pct=(brep_count / n_pos * 100) if n_pos else 0.0,
        solid_count_rate_pct=(solid_count_count / n_pos * 100) if n_pos else 0.0,
        dimension_compliance_rate_pct=(dim_count / n_pos * 100) if n_pos else 0.0,
        export_success_rate_pct=(export_count / n_pos * 100) if n_pos else 0.0,
        gate_pass_rate_pct=(gate_pass_count / n_gate * 100) if n_gate else 0.0,
        verified_rate_pct=(verif_count / n * 100) if n else 0.0,
        positive_verified_rate_pct=(pos_verif_count / n_pos * 100) if n_pos else 0.0,
        case_results=results,
        timestamp_utc=timestamp,
    )

    log_dir = Path(output_root) / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    report_file = log_dir / f"benchmark_{int(time.time())}.json"
    with open(report_file, "w", encoding="utf-8") as f:
        json.dump(asdict(summary), f, indent=2)

    return summary
