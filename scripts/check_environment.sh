#!/usr/bin/env bash
# Environment verification script for CAD-LLM.
# Checks Python runtime, CAD libraries, accelerator support, and disk space.

set -uo pipefail

echo "=== CAD-LLM Environment Sanity Check ==="
echo "Date: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo

echo "1. System Information:"
uname -s -m 2>/dev/null || true
if command -v sw_vers >/dev/null 2>&1; then
    sw_vers | sed 's/^/   /'
fi
echo

echo "2. Python Runtime:"
python3 --version | sed 's/^/   /'
echo "   Executable: $(command -v python3)"
echo

echo "3. Available Package Managers & Tooling:"
for tool in git pip uv conda brew; do
    if command -v "$tool" >/dev/null 2>&1; then
        echo "   [✓] $tool: $(command -v "$tool")"
    else
        echo "   [ ] $tool: not found"
    fi
done
echo

echo "4. CAD & Machine Learning Libraries:"
python3 - <<'PYEOF'
import importlib.util
import sys

modules = [
    ("cadquery", "CadQuery CSG Engine"),
    ("OCP", "OpenCASCADE Python Bindings"),
    ("pydantic", "Requirements Validation"),
    ("torch", "PyTorch"),
    ("transformers", "HuggingFace Transformers"),
    ("peft", "PEFT / LoRA"),
    ("mlx", "Apple MLX (Apple Silicon)"),
    ("mlx_lm", "MLX-LM (Apple Silicon)"),
]

for mod_name, desc in modules:
    spec = importlib.util.find_spec(mod_name)
    if spec:
        print(f"   [✓] {desc} ({mod_name}): Available")
    else:
        print(f"   [ ] {desc} ({mod_name}): Not installed")
PYEOF
echo

echo "5. Accelerator Support:"
python3 - <<'PYEOF'
try:
    import torch
    if torch.cuda.is_available():
        print(f"   [✓] CUDA GPU: {torch.cuda.get_device_name(0)} ({round(torch.cuda.get_device_properties(0).total_memory/1e9, 1)} GB VRAM)")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        print("   [✓] Apple Silicon MPS (Metal Performance Shaders): Available")
    else:
        print("   [!] No CUDA or MPS accelerator detected by PyTorch")
except ImportError:
    pass

try:
    import mlx.core as mx
    print("   [✓] Apple MLX Metal Framework: Active")
except ImportError:
    pass
PYEOF
echo

echo "6. Disk Space:"
df -h . | tail -1 | awk '{print "   Available: " $4 " on " $6}'
echo

echo "=== Check Complete ==="
