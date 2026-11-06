# CAD-LLM System Architecture & Technical Specification

## 1. Motivation: The Problem with LLM-Driven CAD

Generative Large Language Models excel at natural language and general-purpose software development, but fail systematically when tasked with generating 3D parametric CAD models for physical manufacturing:

1. **Non-Manifold & Degenerate Topologies**: LLMs frequently produce self-intersecting meshes, zero-thickness walls, unsewn surfaces, or inverted normals that pass Python syntax checking but fail in CAD kernels or downstream CNC/3D printing slicers.
2. **API Hallucinations**: Models hallucinate outdated or fictional CAD APIs (e.g., `cq-editor` GUI helpers like `part.show()`, invalid chaining on 2D workplanes, or non-existent fillet operations).
3. **Missing Constraints & Ambiguous Geometry**: Prompts often omit critical dimensions. Standard LLMs hallucinate arbitrary defaults rather than recognizing missing information.
4. **Arbitrary Code Execution Hazards**: Executing raw, model-generated Python code presents severe security risks (filesystem tampering, network access, infinite loops).

CAD-LLM solves these challenges by combining fine-tuned open-weight language models with a **deterministic, multi-layer verification harness and AST security sandbox**.

---

## 2. End-to-End Pipeline Architecture

```mermaid
flowchart TD
    UserPrompt["Natural Language Prompt / Mechanical Spec"] --> ReqEngine["Requirements Engine (Pydantic Schema)"]
    
    ReqEngine --> CheckReadiness{"Readiness Gate"}
    CheckReadiness -- "Missing Dimensions / Contradictions" --> NeedInfo["Status: NEED_INFO (Clarification Prompt)"]
    CheckReadiness -- "Spec Validated" --> PromptGen["Prompt Formulation (Constrained Engineering Prompt)"]
    
    PromptGen --> LLM["LLM Coder (Qwen / Kimi Moonlight-16B)"]
    LLM --> RawCode["Generated CadQuery Python Code"]
    
    RawCode --> ASTGate{"AST Security Sandbox"}
    ASTGate -- "Unauthorized Calls (os, sys, eval)" --> SecFail["Status: SECURITY_VIOLATION"]
    ASTGate -- "Safe AST & Stripped Exporters" --> Executor["Controlled Execution Sandbox (OCP Kernel)"]
    
    Executor -- "Runtime Exception / Timeout" --> ExecFail["Status: EXECUTION_ERROR"]
    Executor -- "CadQuery Solid Created" --> GeomValidator["Multi-Layer Geometric & Mesh Validator"]
    
    GeomValidator --> BRepCheck{"OpenCASCADE BRepCheck"}
    BRepCheck -- "Invalid Topology / Non-Manifold" --> ValFail["Status: VALIDATION_FAILED"]
    BRepCheck -- "Topologically Valid" --> DimCheck{"Dimension & Mesh Compliance"}
    
    DimCheck -- "Out of Tolerance / Leaking Mesh" --> ValFail
    DimCheck -- "All Checks Passed" --> Exporter["Export Manager (STEP / STL / Manifest)"]
    Exporter --> Verified["Status: VERIFIED_WITHIN_CHECKED_SCOPE"]
```

---

## 3. Core Subsystems

### 3.1 Requirements Engine (`src/cadllm/requirements/`)
- **Schema Validation**: Uses Pydantic v2 to enforce rigorous structural schemas for mechanical families (spacers, shafts, flanges, brackets, enclosures).
- **Four-State Deterministic Readiness**:
  - `NEED_INFO`: Required parameters are missing or contradictory.
  - `READY_FOR_GENERATION`: All mandatory geometric dimensions are present and verified.
  - `VALIDATION_FAILED`: Generated geometry violates engineering constraints.
  - `VERIFIED_WITHIN_CHECKED_SCOPE`: Geometry has passed all topological, physical, and dimensional verification tests.
- **Sourced Values**: Every numerical dimension records its origin (`USER_SPECIFIED`, `CALCULATED`, `STANDARD_TABLE`, `APPROVED_ASSUMPTION`).

### 3.2 AST Security Sandbox (`src/cadllm/execution/runner.py`)
- **Static Analysis**: Parses the generated code using Python's `ast` module before execution.
- **Forbidden AST Nodes**: Completely prohibits imports of dangerous standard libraries (`os`, `sys`, `subprocess`, `socket`, `shutil`, `importlib`, `builtins`) and forbidden builtins (`eval`, `exec`, `open`, `compile`, `__import__`).
- **Exporter Stripping**: Automatically strips rogue hardcoded file writes (e.g., `cq.exporters.export()`) so that file I/O is strictly controlled by the system pipeline.
- **Timeout Enforcement**: Enforces deterministic process timeouts to kill infinite loops or recursive topological operations.

### 3.3 Multi-Layer Geometric & Mesh Validation (`src/cadllm/validation/`)
Validation is not a simple boolean check; it operates across multiple layers:
1. **OpenCASCADE Kernel Verification**: Calls `shape.val().isValid()` through python-OCC / OCP to verify underlying Boundary Representation (B-Rep) topological integrity.
2. **Solid Count Compliance**: Ensures the result is a unified physical solid or valid assembly, catching unmerged multi-body fragments or null bodies.
3. **Positive Volume Check**: Verifies that `shape.val().Volume() > 0.0` to eliminate inverted normals or degenerate zero-volume faces.
4. **Dimensional Compliance**: Measures the 3D bounding box against the specification requirements with configurable mechanical tolerances.
5. **Mesh-Level Tessellation Analysis (`mesh_analysis.py`)**:
   - Analyzes raw STL mesh geometry.
   - Detects disconnected bodies.
   - Verifies watertightness (`open_edges == 0`).
   - Ensures manifold geometry (`non_manifold_edges == 0`).

### 3.4 Export & Provenance Manager (`src/cadllm/export/exporter.py`)
- **Dual Format Export**: Exports verified geometry into both high-precision parametric STEP (ISO 10303-21) and tessellated binary STL formats.
- **Cryptographic Provenance**: Generates a JSON metadata manifest with SHA-256 hashes of the generated code, STEP file, and STL file, alongside timestamps and verification metrics.

---

## 4. Model Strategy: Local vs. Cloud

The CAD-LLM framework is designed with a hybrid compute paradigm:

| Tier | Model | Hardware | Framework | Purpose |
|---|---|---|---|---|
| **Local Edge** | `Qwen2.5-Coder-3B-Instruct` (4-bit) | Apple Silicon (M-Series Mac) | Apple MLX-LM | Fast, zero-cost interactive iteration and offline development |
| **Cloud GPU** | `Moonlight-16B-A3B-Instruct` (MoE) | NVIDIA L4 / A100 (GCP) | PyTorch / BitsAndBytes / HuggingFace | High-capacity reasoning for complex parametric components |
| **Cloud GPU (Alt)** | `Qwen/Qwen3-14B` (Dense) | NVIDIA L4 / A100 (GCP) | PyTorch / HuggingFace | Strong dense coder baseline |

---

## 5. Security & Isolation Model

Executing arbitrary AI-generated code requires strict defensive controls:

1. **In-Process AST Filtering**: Ensures no unauthorized syscalls or modules can be instantiated.
2. **Pure Functional Execution**: The execution namespace contains only `cadquery as cq` and math primitives.
3. **Result Variable Binding**: The CAD kernel extracts the final solid from `result` or `assembly` without allowing the script to write directly to the host filesystem.
