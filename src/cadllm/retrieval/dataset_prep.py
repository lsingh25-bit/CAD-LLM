"""Dataset preparation, cleaning, and conversion for MLX-LM training (Phase C.4).

Converts raw prompt/code pairs into standard MLX-LM fine-tuning formats,
ensuring code is cleaned (rogue export calls removed) and syntactically valid.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Generator

from cadllm.execution.runner import ASTExporterStripper

SYSTEM_PROMPT = (
    "You are an expert CAD engineer. Generate clean, valid CadQuery Python code "
    "that creates the requested 3D model. Assign the final CAD solid or assembly to `result`."
)


def clean_cadquery_code(raw_code: str) -> str | None:
    """Cleans CadQuery code by removing hardcoded export statements.

    Returns cleaned code, or None if the code has a syntax error.
    """
    try:
        tree = ast.parse(raw_code)
    except SyntaxError:
        return None

    stripper = ASTExporterStripper()
    modified_tree = stripper.visit(tree)
    ast.fix_missing_locations(modified_tree)

    return ast.unparse(modified_tree)


def convert_record_to_mlx_chat(input_text: str, cad_code: str) -> dict | None:
    """Converts an input/output pair into MLX-LM chat format."""
    cleaned_code = clean_cadquery_code(cad_code)
    if cleaned_code is None:
        return None

    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": input_text.strip()},
            {"role": "assistant", "content": f"```python\n{cleaned_code}\n```"},
        ]
    }


def process_jsonl_dataset(
    source_jsonl: Path | str,
    output_jsonl: Path | str,
    max_samples: int | None = None,
) -> dict[str, int]:
    """Reads raw JSONL, filters & converts to MLX-LM format, and writes to output."""
    src = Path(source_jsonl)
    dest = Path(output_jsonl)
    dest.parent.mkdir(parents=True, exist_ok=True)

    total_read = 0
    valid_written = 0
    syntax_dropped = 0

    with open(src, "r", encoding="utf-8") as in_f, open(dest, "w", encoding="utf-8") as out_f:
        for line in in_f:
            if not line.strip():
                continue
            total_read += 1
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue

            inp = row.get("input") or row.get("prompt") or ""
            out = row.get("output") or row.get("completion") or row.get("code") or ""
            if not inp or not out:
                continue

            converted = convert_record_to_mlx_chat(inp, out)
            if converted is None:
                syntax_dropped += 1
                continue

            out_f.write(json.dumps(converted) + "\n")
            valid_written += 1

            if max_samples is not None and valid_written >= max_samples:
                break

    return {
        "total_read": total_read,
        "valid_written": valid_written,
        "syntax_dropped": syntax_dropped,
    }
