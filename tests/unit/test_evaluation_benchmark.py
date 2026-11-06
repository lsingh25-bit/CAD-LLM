import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import pytest

from cadllm.evaluation import evaluate_cad_generator, load_golden_cases


def test_load_golden_cases():
    cases = load_golden_cases("tests/golden/evaluation_cases.json")
    assert len(cases) >= 5
    for c in cases:
        assert "id" in c
        assert "description" in c
        assert "spec" in c


def test_evaluate_cad_generator_with_valid_spacer_mock():
    # Mock generator that handles eval_spacer_01 correctly
    def mock_generator(prompt: str) -> str:
        if "spacer" in prompt:
            return """
import cadquery as cq
result = cq.Workplane("XY").circle(12.5).circle(5.0).extrude(15.0)
"""
        return "import cadquery as cq\nresult = None"

    with tempfile.TemporaryDirectory() as tmpdir:
        summary = evaluate_cad_generator(
            code_provider=mock_generator,
            golden_path="tests/golden/evaluation_cases.json",
            output_root=tmpdir,
        )

        assert summary.total_cases >= 5
        # Spacers should pass, other parts without valid code should fail
        assert summary.syntax_valid_count > 0
        spacer_res = next(r for r in summary.case_results if r.case_id == "eval_spacer_01")
        assert spacer_res.overall_verified
        assert spacer_res.brep_valid
        assert spacer_res.volume_positive

        # Verify log output was written
        logs = list((Path(tmpdir) / "logs").glob("benchmark_*.json"))
        assert len(logs) == 1
