# Dataset Provenance, Preparation & Licensing

## 1. Dataset Provenance

The CAD-LLM training pool is based on the CadQuery parametric dataset `ricemonster/IEEE-T-ASE`:

* **Upstream Source**: Derived from `SadilKhan/Text2CAD` and parametric representations from DeepCAD/Onshape.
* **Volume**: 110,263 raw records.
* **Clean Retained Pool**: **99,236 clean training samples**, 5,513 validation samples, and 5,512 test samples.
* **Task Type**: Text-to-CadQuery Python code generation.

---

## 2. Automated Cleaning & Sanitization Pipeline

Raw open-source CAD datasets contain syntax errors, deprecated GUI calls, and security vulnerabilities. The data preparation pipeline (`scripts/audit_and_prepare_dataset.py`) applies strict automated filters:

1. **Exact & Semantic Deduplication**: Removes duplicate prompt-code pairs.
2. **AST Syntax & Safety Verification**: Rejects any sample with syntax errors or unauthorized library imports.
3. **Hardcoded File Export Stripping**: Removes hardcoded `cq.exporters.export()` calls using AST transformation (`ast.NodeTransformer`).
4. **Data Leakage Prevention**: Validates zero contamination between the training pool and the 35 golden evaluation cases.
5. **Format Standardization**: Formats data into standard ChatML conversational format:
   ```json
   {
     "messages": [
       {"role": "system", "content": "You are an expert CAD engineer. Generate clean, valid CadQuery Python code that creates the requested 3D model. Assign the final CAD solid or assembly to `result`."},
       {"role": "user", "content": "<Mechanical prompt describing geometry and dimensions>"},
       {"role": "assistant", "content": "```python\nimport cadquery as cq\n...\nresult = ...\n```"}
     ]
   }
   ```

---

## 3. Data Verification & Quality Control

To verify dataset health and token distribution:

```bash
# Run full data audit and preparation
python scripts/audit_and_prepare_dataset.py

# Verify clean dataset integrity
python scripts/verify_clean_dataset.py
```

---

## 4. Licensing Matrix

| Component | Upstream Origin | Current License | Scope of Use |
|---|---|---|---|
| **Base Model (Local)** | `Qwen/Qwen2.5-Coder-3B-Instruct` | Qwen Research License | Non-commercial research / evaluation |
| **Base Model (Cloud)** | `moonshotai/Moonlight-16B-A3B-Instruct` | Apache 2.0 | Commercial-friendly open weights |
| **Base Model (Cloud Alt)** | `Qwen/Qwen3-14B` | Apache 2.0 | Commercial-friendly open weights |
| **Training Dataset** | `ricemonster/IEEE-T-ASE` (via Text2CAD) | CC BY-NC-SA 4.0 | Non-commercial research only |
| **CAD Kernel** | CadQuery / OpenCASCADE (OCP) | Apache 2.0 / LGPL-2.1 | Permissive / copyleft-on-library-modification |
| **CAD-LLM Framework** | Synqit CAD-LLM Lab | Apache 2.0 | Permissive open-source |

> [!IMPORTANT]
> **Commercial Readiness Roadmap**:
> To transition CAD-LLM from an open research framework to a commercial production deployment:
> 1. Use Apache 2.0 base models (e.g., `Moonlight-16B-A3B-Instruct` or `Qwen3-14B`).
> 2. Replace the `IEEE-T-ASE` (CC BY-NC-SA 4.0) dataset with a commercially synthesized CadQuery dataset generated via procedural CAD grammars or permissively licensed engineering parts.
