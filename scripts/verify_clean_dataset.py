#!/usr/bin/env python3
"""Verification script for clean CadQuery dataset.

Runs each example through the execution and validation pipeline,
recording per-example results and generating a validation report.
"""

import ast
import json
import re
import sys
from dataclasses import dataclass, asdict
from pathlib import Path
from datetime import datetime

# Add src to path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cadllm.execution.runner import execute_cadquery_code
from cadllm.validation.geometric import validate_cad_geometry


@dataclass
class VerificationResult:
    """Result of verifying a single example."""
    id: str
    category: str
    syntax_valid: bool
    no_scale_factors: bool
    no_export_calls: bool
    has_result_var: bool
    execution_success: bool
    execution_error: str | None
    geometry_valid: bool
    geometry_checks_passed: list[str]
    geometry_checks_failed: list[str]
    solid_count: int
    volume_mm3: float
    bbox_x: float
    bbox_y: float
    bbox_z: float
    expected_x: float
    expected_y: float
    expected_z: float
    tolerance_mm: float
    dimension_x_pass: bool
    dimension_y_pass: bool
    dimension_z_pass: bool
    overall_pass: bool
    notes: list[str]


def extract_code_from_markdown(content: str) -> str:
    """Extract Python code from markdown code block."""
    match = re.search(r'```python\n(.*?)```', content, re.DOTALL)
    if match:
        return match.group(1).strip()
    return content.strip()


def verify_example(record: dict) -> VerificationResult:
    """Verify a single training example."""
    notes = []
    
    # Extract metadata
    example_id = record.get("id", "unknown")
    category = record.get("category", "unknown")
    metadata = record.get("metadata", {})
    expected = metadata.get("expected_dimensions", {})
    tolerance = metadata.get("tolerance_mm", 1.0)
    
    # Extract code from assistant message
    messages = record.get("messages", [])
    if len(messages) < 3:
        return VerificationResult(
            id=example_id, category=category,
            syntax_valid=False, no_scale_factors=False, no_export_calls=False,
            has_result_var=False, execution_success=False,
            execution_error="Invalid message structure",
            geometry_valid=False, geometry_checks_passed=[], geometry_checks_failed=[],
            solid_count=0, volume_mm3=0, bbox_x=0, bbox_y=0, bbox_z=0,
            expected_x=expected.get("x", 0), expected_y=expected.get("y", 0),
            expected_z=expected.get("z", 0), tolerance_mm=tolerance,
            dimension_x_pass=False, dimension_y_pass=False, dimension_z_pass=False,
            overall_pass=False, notes=["Invalid message structure"]
        )
    
    code = extract_code_from_markdown(messages[2].get("content", ""))
    
    # 1. Syntax check
    syntax_valid = True
    try:
        ast.parse(code)
    except SyntaxError as e:
        syntax_valid = False
        notes.append(f"Syntax error: {e}")
    
    # 2. Check for forbidden patterns
    no_scale_factors = not bool(re.search(r'\*\s*0\.\d+', code))
    if not no_scale_factors:
        notes.append("Contains scale factor pattern (* 0.xxx)")
    
    no_export_calls = 'cq.exporters.export' not in code
    if not no_export_calls:
        notes.append("Contains export call")
    
    has_result_var = 'result' in code and bool(re.search(r'\bresult\s*=', code))
    if not has_result_var:
        notes.append("Does not assign to 'result' variable")
    
    # 3. Execution
    execution_success = False
    execution_error = None
    geometry_valid = False
    geometry_checks_passed = []
    geometry_checks_failed = []
    solid_count = 0
    volume_mm3 = 0.0
    bbox_x = bbox_y = bbox_z = 0.0
    
    if syntax_valid:
        exec_result = execute_cadquery_code(code)
        execution_success = exec_result.success
        if not execution_success:
            execution_error = f"{exec_result.error_type}: {exec_result.error_message}"
            notes.append(f"Execution failed: {execution_error}")
        else:
            # 4. Geometry validation
            geom_result = validate_cad_geometry(exec_result.cad_object)
            geometry_valid = geom_result.is_valid
            geometry_checks_passed = geom_result.passed_checks
            geometry_checks_failed = geom_result.failed_checks
            solid_count = geom_result.solid_count
            volume_mm3 = geom_result.volume
            
            bbox = geom_result.bounding_box
            bbox_x = bbox.get("xlen", 0)
            bbox_y = bbox.get("ylen", 0)
            bbox_z = bbox.get("zlen", 0)
            
            if not geometry_valid:
                notes.append(f"Geometry invalid: {geometry_checks_failed}")
            
            for msg in geom_result.diagnostic_messages:
                notes.append(msg)
    
    # 5. Dimension verification
    expected_x = expected.get("x", 0)
    expected_y = expected.get("y", 0)
    expected_z = expected.get("z", 0)
    
    dimension_x_pass = abs(bbox_x - expected_x) <= tolerance
    dimension_y_pass = abs(bbox_y - expected_y) <= tolerance
    dimension_z_pass = abs(bbox_z - expected_z) <= tolerance
    
    if not dimension_x_pass:
        notes.append(f"X dimension: expected {expected_x}mm, got {bbox_x:.2f}mm")
    if not dimension_y_pass:
        notes.append(f"Y dimension: expected {expected_y}mm, got {bbox_y:.2f}mm")
    if not dimension_z_pass:
        notes.append(f"Z dimension: expected {expected_z}mm, got {bbox_z:.2f}mm")
    
    # Overall pass
    overall_pass = (
        syntax_valid and
        no_scale_factors and
        no_export_calls and
        has_result_var and
        execution_success and
        geometry_valid and
        dimension_x_pass and
        dimension_y_pass and
        dimension_z_pass
    )
    
    return VerificationResult(
        id=example_id,
        category=category,
        syntax_valid=syntax_valid,
        no_scale_factors=no_scale_factors,
        no_export_calls=no_export_calls,
        has_result_var=has_result_var,
        execution_success=execution_success,
        execution_error=execution_error,
        geometry_valid=geometry_valid,
        geometry_checks_passed=geometry_checks_passed,
        geometry_checks_failed=geometry_checks_failed,
        solid_count=solid_count,
        volume_mm3=volume_mm3,
        bbox_x=bbox_x,
        bbox_y=bbox_y,
        bbox_z=bbox_z,
        expected_x=expected_x,
        expected_y=expected_y,
        expected_z=expected_z,
        tolerance_mm=tolerance,
        dimension_x_pass=dimension_x_pass,
        dimension_y_pass=dimension_y_pass,
        dimension_z_pass=dimension_z_pass,
        overall_pass=overall_pass,
        notes=notes,
    )


def main():
    """Run verification on all examples."""
    dataset_path = Path("data/clean_cadquery/examples.jsonl")
    
    if not dataset_path.exists():
        print(f"ERROR: Dataset not found at {dataset_path}")
        sys.exit(1)
    
    print(f"=== Clean CadQuery Dataset Verification ===")
    print(f"Dataset: {dataset_path}")
    print(f"Timestamp: {datetime.utcnow().isoformat()}Z")
    print()
    
    results = []
    
    with open(dataset_path, 'r') as f:
        for line_num, line in enumerate(f, 1):
            if not line.strip():
                continue
            
            try:
                record = json.loads(line)
            except json.JSONDecodeError as e:
                print(f"ERROR: Line {line_num}: Invalid JSON: {e}")
                continue
            
            result = verify_example(record)
            results.append(result)
            
            status = "✓ PASS" if result.overall_pass else "✗ FAIL"
            print(f"{status} | {result.id} | {result.category}")
            
            if not result.overall_pass:
                for note in result.notes:
                    print(f"       {note}")
    
    # Summary
    print()
    print("=" * 60)
    print("SUMMARY")
    print("=" * 60)
    
    total = len(results)
    passed = sum(1 for r in results if r.overall_pass)
    
    print(f"Total examples:     {total}")
    print(f"Passed:             {passed} ({passed/total*100:.1f}%)")
    print(f"Failed:             {total - passed} ({(total-passed)/total*100:.1f}%)")
    print()
    
    # Breakdown by check
    syntax_pass = sum(1 for r in results if r.syntax_valid)
    no_scale_pass = sum(1 for r in results if r.no_scale_factors)
    no_export_pass = sum(1 for r in results if r.no_export_calls)
    result_var_pass = sum(1 for r in results if r.has_result_var)
    exec_pass = sum(1 for r in results if r.execution_success)
    geom_pass = sum(1 for r in results if r.geometry_valid)
    dim_x_pass = sum(1 for r in results if r.dimension_x_pass)
    dim_y_pass = sum(1 for r in results if r.dimension_y_pass)
    dim_z_pass = sum(1 for r in results if r.dimension_z_pass)
    
    print("Check breakdown:")
    print(f"  Syntax valid:       {syntax_pass}/{total}")
    print(f"  No scale factors:   {no_scale_pass}/{total}")
    print(f"  No export calls:    {no_export_pass}/{total}")
    print(f"  Has result var:     {result_var_pass}/{total}")
    print(f"  Execution success:  {exec_pass}/{total}")
    print(f"  Geometry valid:     {geom_pass}/{total}")
    print(f"  Dimension X pass:   {dim_x_pass}/{total}")
    print(f"  Dimension Y pass:   {dim_y_pass}/{total}")
    print(f"  Dimension Z pass:   {dim_z_pass}/{total}")
    print()
    
    # Category breakdown
    categories = {}
    for r in results:
        if r.category not in categories:
            categories[r.category] = {"total": 0, "passed": 0}
        categories[r.category]["total"] += 1
        if r.overall_pass:
            categories[r.category]["passed"] += 1
    
    print("By category:")
    for cat, stats in sorted(categories.items()):
        print(f"  {cat}: {stats['passed']}/{stats['total']}")
    
    # Save results to JSON
    output_path = Path("data/clean_cadquery/verification_results.json")
    with open(output_path, 'w') as f:
        json.dump({
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "dataset_path": str(dataset_path),
            "total_examples": total,
            "passed": passed,
            "failed": total - passed,
            "results": [asdict(r) for r in results],
        }, f, indent=2)
    
    print()
    print(f"Results saved to: {output_path}")
    
    # Return exit code based on pass rate
    if passed == total:
        print("\n✓ All examples verified successfully!")
        return 0
    else:
        print(f"\n✗ {total - passed} examples failed verification")
        return 1


if __name__ == "__main__":
    sys.exit(main())
