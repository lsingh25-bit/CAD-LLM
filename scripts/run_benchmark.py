"""Expanded 35-case benchmark evaluation for Base Model and LoRA Adapters.

Phase 2 requirement:
- Evaluates models on identical 35-case golden mechanical test suite.
- Strictly identical decoding settings (temp=0.0, max_tokens=768).
- Measures:
  1. Positive Case Verification (OpenCASCADE BRepCheck, solid count, dimensions)
  2. Syntax validity rate
  3. Controlled execution rate
  4. STEP / STL export success
  5. Safety Gate Rejection of missing & contradictory specifications
- Saves per-case outputs and detailed JSON reports.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import time
from pathlib import Path

from cadllm.evaluation.evaluator import evaluate_cad_generator, load_golden_cases
from cadllm.generation.generator import CadQueryGenerator


def run_benchmark(
    adapter_path: str | None = None,
    tag: str = "base_model",
    output_json: str | None = None,
    output_root: str = "outputs",
):
    print(f"\n=======================================================")
    print(f"RUNNING EXPANDED BENCHMARK: {tag.upper()}")
    print(f"Adapter: {adapter_path or 'NONE (Pretrained Base Model)'}")
    print(f"=======================================================")

    cases = load_golden_cases("tests/golden/evaluation_cases.json")
    print(f"Loaded {len(cases)} benchmark cases (30 positive, 5 safety gates).")

    start_init = time.time()
    gen = CadQueryGenerator(
        model_id="mlx-community/Qwen2.5-Coder-3B-Instruct-4bit",
        adapter_path=adapter_path,
        temperature=0.0,
        max_tokens=768,
    )
    # Trigger load
    gen._ensure_loaded()
    print(f"Model initialized in {time.time() - start_init:.2f}s.")

    start_eval = time.time()
    summary = evaluate_cad_generator(
        code_provider=lambda prompt: gen.generate_code_from_prompt(prompt),
        golden_path="tests/golden/evaluation_cases.json",
        output_root=output_root,
    )
    eval_dur = time.time() - start_eval

    print(f"\n================ RESULTS: {tag.upper()} ================")
    print(f"Total Cases:                 {summary.total_cases}")
    print(f"Positive CAD Cases:          {summary.positive_cases_count}")
    print(f"Safety Gate Cases:           {summary.gate_cases_count}")
    print("---------------- Metric Breakdown ----------------------")
    print(f"Syntax Valid:                {summary.syntax_valid_count}/{summary.positive_cases_count} ({summary.syntax_rate_pct:.1f}%)")
    print(f"Execution Succeeded:         {summary.execution_success_count}/{summary.positive_cases_count} ({summary.execution_rate_pct:.1f}%)")
    print(f"OpenCASCADE Valid BRep:      {summary.brep_valid_count}/{summary.positive_cases_count} ({summary.brep_rate_pct:.1f}%)")
    print(f"Solid Count Correct:         {summary.solid_count_ok_count}/{summary.positive_cases_count} ({summary.solid_count_rate_pct:.1f}%)")
    print(f"Dimension Compliant:         {summary.dimension_match_count}/{summary.positive_cases_count} ({summary.dimension_compliance_rate_pct:.1f}%)")
    print(f"STEP/STL Export Succeeded:   {summary.export_success_count}/{summary.positive_cases_count} ({summary.export_success_rate_pct:.1f}%)")
    print(f"Safety Gate Enforced:        {summary.gate_passed_count}/{summary.gate_cases_count} ({summary.gate_pass_rate_pct:.1f}%)")
    print("---------------- Overall Deliverable -------------------")
    print(f"Positive Verified Rate:      {sum(1 for r in summary.case_results if r.expected_status == 'VERIFIED_WITHIN_CHECKED_SCOPE' and r.overall_verified)}/{summary.positive_cases_count} ({summary.positive_verified_rate_pct:.1f}%)")
    print(f"Total Suite Verified:        {summary.verified_count}/{summary.total_cases} ({summary.verified_rate_pct:.1f}%)")
    print(f"Evaluation Duration:         {eval_dur:.1f}s")
    print("========================================================")

    # Print summary per case
    for r in summary.case_results:
        status_icon = "✅" if r.overall_verified else "❌"
        gate_str = f" [GATE:{r.expected_status}]" if r.expected_status != "VERIFIED_WITHIN_CHECKED_SCOPE" else ""
        print(f"{status_icon} [{r.case_id}]{gate_str} {r.object_type}: actual={r.actual_status}, brep={r.brep_valid}")
        if r.error and not r.overall_verified:
            print(f"    Failure Reason: {r.error}")

    out_path = Path(output_json or f"outputs/logs/benchmark_{tag}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(dataclasses.asdict(summary), f, indent=2)
    print(f"\nDetailed evaluation report saved to {out_path}\n")

    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter-path", type=str, default=None)
    parser.add_argument("--tag", type=str, default="base_model")
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()

    run_benchmark(
        adapter_path=args.adapter_path,
        tag=args.tag,
        output_json=args.output,
    )
