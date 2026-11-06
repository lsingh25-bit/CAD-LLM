# Contributing to CAD-LLM

We welcome contributions to CAD-LLM! Whether you are improving geometric validation, contributing new parametric object families, or training new model adapters, here is how you can get started.

---

## 1. Development Environment Setup

```bash
# 1. Clone repository
git clone https://github.com/lsingh25-bit/CAD-LLM.git
cd CAD-LLM

# 2. Create virtual environment (Python 3.10 - 3.13 supported)
python3 -m venv .venv
source .venv/bin/activate

# 3. Install development dependencies
pip install -e ".[dev]"

# 4. Verify environment setup
bash scripts/check_environment.sh
pytest
```

---

## 2. Where to Contribute

### A. Expanding Object Schemas (`src/cadllm/requirements/`)
To support new mechanical families (e.g., gears, housings, bearings, springs):
1. Define the parameters in `src/cadllm/requirements/schema.py` using Pydantic.
2. Register required fields in the family validation dictionary in `src/cadllm/requirements/validate.py`.
3. Add positive and negative unit test cases in `tests/unit/test_requirements_schema.py`.

### B. Adding Geometric Validation Rules (`src/cadllm/validation/`)
To introduce new manufacturing constraints (e.g., wall thickness checks, draft angle checks, overhang limits):
1. Add check logic in `src/cadllm/validation/geometric.py` or `src/cadllm/validation/mesh_analysis.py`.
2. Ensure checks run deterministically on OpenCASCADE BRep shapes or STL tessellations.
3. Verify with unit tests in `tests/unit/test_execution_and_validation.py`.

### C. Expanding the Golden Benchmark (`tests/golden/evaluation_cases.json`)
When contributing new golden evaluation cases:
- Must represent real mechanical engineering components.
- Must specify unambiguous geometric dimensions.
- Zero overlap with public training data (ensure zero data leakage).

---

## 3. Pull Request Guidelines

Before submitting a Pull Request:
1. Ensure all unit and integration tests pass:
   ```bash
   pytest
   ```
2. Verify code formatting and linting:
   ```bash
   flake8 src tests
   ```
3. Never commit large model weights (`.safetensors`, `.bin`), raw datasets, or private tokens to Git (enforced via `.gitignore`).
