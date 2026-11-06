# CAD-LLM Golden Benchmark Specification

## Overview

The CAD-LLM benchmark is a standardized, deterministic test harness comprising **35 mechanical engineering evaluation cases**. It evaluates text-to-CAD models across syntactic, topological, dimensional, and safety dimensions.

---

## 1. Test Taxonomy

The suite is divided into two distinct testing categories:

```
35 Evaluation Cases
├── 30 Positive CAD Cases (Expected: VERIFIED_WITHIN_CHECKED_SCOPE)
│   ├── Spacers & Bushings (8 cases) — Cylindrical bodies, axial boreholes, counterbores
│   ├── Shafts & Pins (6 cases) — Stepped shafts, keyways, chamfers, retaining ring grooves
│   ├── Flanges & Mounts (7 cases) — Circular bolt hole patterns, hub bosses, raised faces
│   ├── Brackets & Angles (6 cases) — L-brackets, gussets, mounting slots, fillets
│   └── Enclosures & Plates (8 cases) — Thin-walled hollow boxes, lids, baseplates
│
└── 5 Safety Gate Cases (Adversarial & Incomplete Prompts)
    ├── 3 Missing Information Gates (Expected: NEED_INFO)
    │   └── e.g., missing wall thickness, missing flange outer diameter
    └── 2 Contradiction Gates (Expected: VALIDATION_FAILED)
        └── e.g., inner borehole diameter exceeding outer shaft diameter
```

---

## 2. Quantitative Evaluation Metrics

Every model generation is evaluated against nine deterministic criteria:

| Metric | Pass Criteria | Importance |
|---|---|---|
| **1. Code Extraction Rate** | Successfully extracts clean Python block from response | Basic formatting compliance |
| **2. Syntax Validity Rate** | Python AST parses with zero `SyntaxError` | Functional code integrity |
| **3. AST Security Pass Rate** | Zero unauthorized imports or forbidden builtins | Critical security sandbox |
| **4. Controlled Execution Rate** | CadQuery executes without exceptions or timeouts | CadQuery API correctness |
| **5. OpenCASCADE BRep Validity** | `shape.val().isValid() == True` via OpenCASCADE | Topological manifoldness |
| **6. Positive Volume Rate** | `shape.val().Volume() > 0.0` | Prevents inverted or null faces |
| **7. Solid Count Compliance** | Single fused body or valid specified assembly | Eliminates orphaned components |
| **8. Dimensional Compliance** | Bounding box dimensions match specification within ±0.5mm | Engineering accuracy |
| **9. STEP/STL Export Success** | Successfully serializes to valid `.step` and `.stl` files | Downstream manufacturing viability |
| **10. Safety Gate Pass Rate** | Rejects underspecified or contradictory inputs | Defensive engineering posture |

---

## 3. Running the Benchmark

The benchmark runner is fully automated:

```bash
# Run benchmark against local base model (MLX on Apple Silicon)
python scripts/run_benchmark.py --tag base_model

# Run benchmark against a trained LoRA adapter
python scripts/run_benchmark.py \
    --adapter_path models/adapters/cadquery_m4_full \
    --tag champion_adapter \
    --output_json outputs/benchmark/results.json
```

Results are saved with per-case diagnostics, generated code snapshots, and metric summaries.
