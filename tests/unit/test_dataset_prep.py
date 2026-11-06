import sys
import tempfile
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import pytest

from cadllm.retrieval import convert_record_to_mlx_chat, clean_cadquery_code, process_jsonl_dataset


def test_clean_cadquery_code_strips_export():
    raw = """
import cadquery as cq
res = cq.Workplane('XY').box(10, 10, 10)
cq.exporters.export(res, 'sample.stl')
"""
    cleaned = clean_cadquery_code(raw)
    assert cleaned is not None
    assert "cq.exporters.export" not in cleaned
    assert "box(10, 10, 10)" in cleaned


def test_clean_cadquery_code_rejects_syntax_error():
    broken = "import cadquery as cq\nres = (open bracket"
    assert clean_cadquery_code(broken) is None


def test_convert_record_to_mlx_chat():
    rec = convert_record_to_mlx_chat(
        "Make a box of 10mm",
        "import cadquery as cq\nresult = cq.Workplane('XY').box(10, 10, 10)\ncq.exporters.export(result, 'out.stl')"
    )
    assert rec is not None
    assert "messages" in rec
    msgs = rec["messages"]
    assert len(msgs) == 3
    assert msgs[0]["role"] == "system"
    assert msgs[1]["role"] == "user"
    assert "Make a box of 10mm" in msgs[1]["content"]
    assert msgs[2]["role"] == "assistant"
    assert "cq.exporters.export" not in msgs[2]["content"]


def test_process_jsonl_dataset():
    sample_data = [
        {"input": "Make a cylinder", "output": "import cadquery as cq\nresult = cq.Workplane('XY').cylinder(10, 5)"},
        {"input": "Broken code", "output": "invalid python code {{}"},
        {"input": "Make a cube", "output": "import cadquery as cq\nresult = cq.Workplane('XY').box(5, 5, 5)"},
    ]

    with tempfile.TemporaryDirectory() as tmpdir:
        src = Path(tmpdir) / "raw.jsonl"
        dest = Path(tmpdir) / "converted.jsonl"

        with open(src, "w") as f:
            for row in sample_data:
                f.write(json.dumps(row) + "\n")

        stats = process_jsonl_dataset(src, dest)
        assert stats["total_read"] == 3
        assert stats["valid_written"] == 2
        assert stats["syntax_dropped"] == 1

        with open(dest) as f:
            lines = [json.loads(line) for line in f]
            assert len(lines) == 2
            assert "messages" in lines[0]
