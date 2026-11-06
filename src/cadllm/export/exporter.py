"""Controlled CAD model exporter with metadata tracking (Phase C.6).

Safely exports CadQuery objects to STEP and STL formats into the
`outputs/` directory structure with deterministic hash and metadata tracking.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cadquery as cq

from cadllm.validation.geometric import GeometricValidationResult, extract_shape


@dataclass
class ExportResult:
    export_id: str
    step_path: str
    stl_path: str
    code_path: str
    metadata_path: str
    step_size_bytes: int
    stl_size_bytes: int
    validation_passed: bool
    timestamp_utc: str


def export_cad_model(
    cad_obj: Any,
    export_id: str,
    raw_code: str,
    validation_result: GeometricValidationResult,
    output_root: Path | str = "outputs",
    spec_summary: dict[str, Any] | None = None,
) -> ExportResult:
    """Exports a validated CadQuery object to STEP and STL with full metadata."""
    root = Path(output_root)
    step_dir = root / "step"
    stl_dir = root / "stl"
    code_dir = root / "code"
    meta_dir = root / "metadata"

    step_dir.mkdir(parents=True, exist_ok=True)
    stl_dir.mkdir(parents=True, exist_ok=True)
    code_dir.mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)

    step_path = step_dir / f"{export_id}.step"
    stl_path = stl_dir / f"{export_id}.stl"
    code_path = code_dir / f"{export_id}.py"
    meta_path = meta_dir / f"{export_id}.json"

    # Save code snapshot
    with open(code_path, "w", encoding="utf-8") as f:
        f.write(raw_code)

    # Perform STEP and STL export
    cq.exporters.export(cad_obj, str(step_path), exportType="STEP")
    cq.exporters.export(cad_obj, str(stl_path), exportType="STL")

    step_size = step_path.stat().st_size if step_path.exists() else 0
    stl_size = stl_path.stat().st_size if stl_path.exists() else 0

    # Compute checksums
    step_hash = hashlib.sha256(step_path.read_bytes()).hexdigest() if step_size > 0 else ""
    stl_hash = hashlib.sha256(stl_path.read_bytes()).hexdigest() if stl_size > 0 else ""

    timestamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    metadata = {
        "export_id": export_id,
        "timestamp_utc": timestamp,
        "files": {
            "step": {
                "path": str(step_path),
                "size_bytes": step_size,
                "sha256": step_hash,
            },
            "stl": {
                "path": str(stl_path),
                "size_bytes": stl_size,
                "sha256": stl_hash,
            },
            "code": {
                "path": str(code_path),
            },
        },
        "validation": asdict(validation_result),
        "specification": spec_summary or {},
    }

    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    return ExportResult(
        export_id=export_id,
        step_path=str(step_path),
        stl_path=str(stl_path),
        code_path=str(code_path),
        metadata_path=str(meta_path),
        step_size_bytes=step_size,
        stl_size_bytes=stl_size,
        validation_passed=validation_result.is_valid,
        timestamp_utc=timestamp,
    )
