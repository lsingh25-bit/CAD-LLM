# CAD-LLM: Deterministic Text-to-Parametric-CAD Generation & Verification

[![Python 3.10+](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue.svg)](https://www.python.org/downloads/)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-green.svg)](LICENSE)
[![Tests: 54 Passed](https://img.shields.io/badge/tests-54%20passed%20(100%25)-brightgreen.svg)](tests/)
[![CAD Kernel: OpenCASCADE](https://img.shields.io/badge/CAD%20Kernel-OpenCASCADE%20%2F%20CadQuery-red.svg)](https://cadquery.readthedocs.io/)
[![Compute: Local Metal & Cloud CUDA](https://img.shields.io/badge/Compute-Apple%20Metal%20%2B%20NVIDIA%20L4-orange.svg)](docs/cloud_training_playbook.md)

**CAD-LLM** is an open-source framework for synthesizing verified, manufacturing-ready 3D parametric CAD models from natural language. By pairing modern open-weight language models with an **in-process AST security sandbox** and a **multi-layer OpenCASCADE boundary representation (B-Rep) validator**, CAD-LLM eliminates the hallucinations, self-intersecting meshes, and execution hazards common to raw LLM code generation.

---

## Why CAD-LLM? (Problem Statement & Rationale)

General-purpose Large Language Models write syntactically plausible Python code, but fail systematically in mechanical engineering contexts:

1. **Non-Manifold Topologies & Ghost Geometry**: LLMs routinely generate self-intersecting surfaces, paper-thin zero-volume walls, or disjoint floating bodies that pass Python syntax checks but crash slicers and CNC toolpaths.
2. **API Hallucinations**: Models invent non-existent CAD methods (such as GUI helpers like `part.show()`, or performing 3D cuts on unextruded 2D sketch workplanes).
3. **Missing Constraints & Underspecified Prompts**: When a human prompt omits a critical dimension (such as wall thickness or borehole radius), standard LLMs silently invent arbitrary numbers instead of requesting clarification.
4. **Arbitrary Code Execution Vulnerabilities**: Directly executing AI-generated Python scripts on an engineering workstation creates severe security risks (filesystem access, network calls, resource exhaustion).

**The CAD-LLM Solution:**
* **CadQuery as Target Language**: Models generate high-level, parametric Constructive Solid Geometry (CSG) in Python, which compiles to mathematically exact B-Rep solids rather than lossy polygon meshes.
* **Fail-Closed AST Sandbox**: Code is statically verified before execution, blocking all unauthorized modules (`os`, `sys`, `subprocess`, `socket`, `eval`).
* **Multi-Layer Physical Verification**: Output geometry is validated against OpenCASCADE topological validity (`isValid()`), positive volume checks, solid count compliance, bounding-box dimensional tolerances, and STL mesh watertightness.
* **Deterministic Gate Rejection**: Underspecified or contradictory requirements trigger defensive `NEED_INFO` states rather than hallucinated solids.

---

## End-to-End Pipeline Architecture

```
User Prompt (Natural Language or Structured Spec)
       │
       ▼
┌────────────────────────────────────────────────────────┐
│ 1. Requirements Engine (Pydantic Schema)               │
│    • Schema validation & unit normalization            │
│    • Missing-dimension & contradiction detection       │
│    • Readiness states: NEED_INFO vs. READY             │
└───────────────────────┬────────────────────────────────┘
                        │
                        ▼
┌────────────────────────────────────────────────────────┐
│ 2. Generation Engine (Local MLX / Cloud PyTorch)       │
│    • Prompt formulation with engineering constraints   │
│    • Base / Fine-tuned LLMs (Qwen, Moonlight-16B MoE)  │
└───────────────────────┬────────────────────────────────┘
                        │
                        ▼
┌────────────────────────────────────────────────────────┐
│ 3. AST Security Sandbox                                │
│    • Static AST inspection (prohibits os, sys, eval)   │
│    • Automatic stripping of rogue hardcoded exporters  │
│    • Execution timeout enforcement                     │
└───────────────────────┬────────────────────────────────┘
                        │
                        ▼
┌────────────────────────────────────────────────────────┐
│ 4. OpenCASCADE Kernel & Mesh Validation                │
│    • BRepCheck: Topological manifoldness & sewing      │
│    • Volume & solid count compliance (no orphans)      │
│    • Bounding-box dimensional tolerance verification   │
│    • Tessellation analysis (watertight, zero holes)    │
└───────────────────────┬────────────────────────────────┘
                        │
                        ▼
┌────────────────────────────────────────────────────────┐
│ 5. Export & Provenance Manager                         │
│    • Parametric STEP (ISO 10303-21)                    │
│    • Tessellated binary STL                            │
│    • SHA-256 cryptographic provenance metadata         │
└────────────────────────────────────────────────────────┘
```

---

## File Structure & Module Responsibilities

```
cad-llm-lab/
├── config/
│   └── model.yaml                  # Model definitions, context windows, decoding params
├── data/                           # Training, validation, and test dataset splits (license-gated)
├── docs/                           # Technical documentation & architectural specifications
│   ├── architecture.md             # End-to-end design, security model, and validation pipeline
│   ├── benchmark_specification.md  # 35-case golden benchmark taxonomy and metric definitions
│   ├── cloud_training_playbook.md  # Complete GCP L4 GPU setup & Moonlight-16B QLoRA runbook
│   ├── contributing.md             # Contribution guidelines, development workflow, and testing
│   └── data_and_licensing.md       # Dataset provenance, AST sanitization, and licensing matrix
├── models/
│   ├── base/                       # Local base model cache (Qwen 3B / 14B)
│   └── adapters/                   # Fine-tuned LoRA adapter checkpoints
├── outputs/                        # Generated CAD artifacts (STEP, STL, code, SHA-256 metadata)
├── scripts/                        # Production entry points and CLI tools
│   ├── audit_and_prepare_dataset.py# Automated dataset deduplication, AST sanitization, and split builder
│   ├── check_environment.sh        # Sanity check for Python, CadQuery, OpenCASCADE, and GPU drivers
│   ├── interactive_cad.py          # Interactive CLI for testing prompts with real-time validation & export
│   ├── run_benchmark.py            # Automated 35-case mechanical benchmark evaluation runner
│   ├── train_cloud.py              # Cloud GPU QLoRA trainer (NVIDIA L4/A100, 4-bit NF4, MoE support)
│   └── verify_clean_dataset.py     # Integrity and AST compliance verifier for dataset splits
├── src/
│   └── cadllm/                     # Core Python package
│       ├── requirements/           # Pydantic schemas, sourced values, readiness state machine
│       ├── generation/             # Prompt formulation and LLM inference interfaces (MLX & PyTorch)
│       ├── execution/              # AST security analyzer, exporter stripper, sandboxed runner
│       ├── validation/             # OpenCASCADE BRep checks, dimensional compliance, mesh analysis
│       ├── export/                 # STEP/STL export manager and SHA-256 provenance logger
│       ├── pipeline/               # End-to-end orchestrator binding requirements to export
│       └── evaluation/             # Benchmark evaluation harness and golden case runner
└── tests/                          # Automated test suite (100% pass rate)
    ├── golden/                     # Golden mechanical cases (30 positive + 5 safety gates)
    ├── integration/                # End-to-end pipeline integration tests
    └── unit/                       # Unit tests for requirements, AST sandbox, and geometric validator
```

---

## Key Functionalities

| Module | Core Capability |
|---|---|
| **Requirements Engine** (`cadllm.requirements`) | Validates specifications against parametric schemas (`Spacer`, `Shaft`, `Flange`, `Bracket`, `Enclosure`), detecting missing dimensions and physical contradictions before generating code. |
| **AST Security Sandbox** (`cadllm.execution`) | Statically inspects the Python AST to block unauthorized imports, strips hardcoded export statements, and executes code in an isolated namespace with strict timeout handling. |
| **Geometric & Mesh Validator** (`cadllm.validation`) | Queries the OpenCASCADE kernel (`isValid()`, `Volume()`) and performs raw STL mesh analysis to verify watertightness (`open_edges == 0`) and dimensional accuracy against target requirements. |
| **Interactive Terminal CLI** (`scripts/interactive_cad.py`) | Interactive developer tool supporting multi-line engineering prompts, model selection, live geometry inspection, and one-click STEP/STL export. |
| **Cloud GPU Trainer** (`scripts/train_cloud.py`) | Production QLoRA training harness supporting Kimi (`Moonlight-16B-A3B-Instruct`) and Qwen models in 4-bit precision with MoE router isolation. |
| **Standardized Benchmark** (`scripts/run_benchmark.py`) | Evaluates models on 35 deterministic mechanical cases covering 9 part families and 5 adversarial safety gate cases. |

---

## Quickstart

### 1. Installation

```bash
# Clone repository
git clone https://github.com/lsingh25-bit/CAD-LLM.git
cd CAD-LLM

# Create and activate virtual environment (Python 3.10 to 3.13)
python3 -m venv .venv
source .venv/bin/activate

# Install package in editable mode with development dependencies
pip install -e ".[dev]"

# Install CadQuery and OpenCASCADE OCP
pip install cadquery cadquery-ocp
```

### 2. Verify System Environment & Run Tests

```bash
# Verify CadQuery and CAD kernel bindings
bash scripts/check_environment.sh

# Run the automated test suite (54 unit and integration tests)
pytest
```

### 3. Interactive CAD Generation

Launch the interactive CLI to generate and validate 3D models from natural language:

```bash
# Interactive mode with multi-line prompt support
python scripts/interactive_cad.py

# Direct CLI generation with STEP/STL output
python scripts/interactive_cad.py \
    --prompt "Create a mounting flange with an outer diameter of 80mm, inner bore of 25mm, thickness of 12mm, and 4 bolt holes of 6mm diameter on a 60mm bolt circle."
```

Artifacts are exported to `outputs/interactive/` with full provenance logs:
- `geometry.step` — High-precision parametric CAD file
- `geometry.stl` — Binary 3D mesh for slicing / 3D printing
- `code.py` — Sanitized, executable CadQuery script
- `metadata.json` — Cryptographic SHA-256 hashes and geometric metrics

---

## Benchmark Suite

CAD-LLM includes a deterministic 35-case mechanical benchmark (`tests/golden/evaluation_cases.json`):

* **30 Positive Cases**: Spacers, stepped shafts, bolt flanges, L-brackets, thin-wall enclosures, mounting plates, and pulleys.
* **5 Safety Gate Cases**: Underspecified prompts and contradictory constraints (ensures the model halts with `NEED_INFO` or `VALIDATION_FAILED` rather than hallucinating geometry).

```bash
# Run the benchmark against a model or adapter
python scripts/run_benchmark.py \
    --adapter_path models/adapters/cadquery_cloud_adapter \
    --tag moonlight_16b \
    --output_json outputs/benchmark/results.json
```

---

## Cloud Fine-Tuning (Kimi Moonlight-16B & Qwen)

For large-scale fine-tuning on cloud GPUs (e.g., Google Cloud NVIDIA L4 24GB at ~₹36/hr spot):

```bash
# Launch 4-bit QLoRA training on NVIDIA L4 / A100
python scripts/train_cloud.py \
    --model_id moonshotai/Moonlight-16B-A3B-Instruct \
    --train_file data/train.jsonl \
    --valid_file data/valid.jsonl \
    --output_dir models/adapters/moonlight_cad_v1 \
    --max_steps 2000 \
    --batch_size 1 \
    --grad_accum 16
```

See [docs/cloud_training_playbook.md](docs/cloud_training_playbook.md) for the complete cloud setup guide, disk partitioning, and troubleshooting playbook.

---

## Future Roadmap & Community Contribution

We are actively expanding CAD-LLM toward multi-part assembly reasoning and real-time visual grounding:

1. **Deterministic Multi-Part Assembly Engine**: Extending the requirements engine to model mate constraints, fasteners, and clearance fits across multiple interacting components.
2. **Synthetic Dimension-Aware Dataset**: Creating procedurally synthesized, commercially licensed CadQuery training corpora with randomized engineering constraints.
3. **Visual Feedback & Bidirectional Mesh Diffing**: Adding automated multi-view 2D rendering and visual verification to compare rendered CAD models against reference drawings.
4. **Assembly Constraint Solver Integration**: Interfacing with FreeCAD and Onshape assembly constraint solvers for kinematic validation.

See [docs/contributing.md](docs/contributing.md) for instructions on adding new CAD schemas, validation kernels, and benchmark cases.

---

## License & Attribution

- **CAD-LLM Codebase**: Licensed under the [Apache License, Version 2.0](LICENSE).
- **CadQuery & OpenCASCADE**: Apache 2.0 / LGPL-2.1.
- **Dataset Notice**: Training data derived from research datasets (`IEEE-T-ASE` / `Text2CAD`) is restricted to non-commercial research use. See [docs/data_and_licensing.md](docs/data_and_licensing.md) for the commercialization roadmap.
