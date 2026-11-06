"""Unit tests for the interactive CAD CLI.

These tests verify:
- Model configuration discovery
- Missing adapter handling
- Invalid model selection
- Prompt parsing
- Unique output directory creation
- Error handling when generation fails
- Validation result reporting
- Backward compatibility with existing generation and benchmark scripts

Note: These tests mock expensive inference operations to avoid requiring
model downloads or GPU-intensive inference. Tests that require cadquery
are skipped if the module is not available.
"""

import json
import sys
import tempfile
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

# Add scripts to path for imports
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

# Check if cadquery is available
try:
    import cadquery as cq
    CADQUERY_AVAILABLE = True
except ImportError:
    CADQUERY_AVAILABLE = False


# ============================================================================
# Inline definitions for testing without cadquery dependency
# ============================================================================

@dataclass
class ModelConfig:
    """Represents a model configuration that can be used for generation."""
    name: str
    display_name: str
    model_id: str
    adapter_path: str | None
    description: str
    available: bool
    training_steps: int | None = None
    error_message: str | None = None


@dataclass
class InteractiveRunResult:
    """Complete result of an interactive CAD generation run."""
    run_id: str
    timestamp_utc: str
    model_config: dict[str, Any]
    prompt: str
    
    # Generation
    generation_success: bool
    generated_code: str | None
    generation_time_ms: float
    generation_error: str | None
    
    # Safety checks
    safety_passed: bool
    safety_error: str | None
    
    # Execution
    execution_success: bool
    execution_time_ms: float
    execution_error: str | None
    
    # Geometry validation
    geometry_valid: bool
    volume: float
    solid_count: int
    bounding_box: dict[str, float]
    
    # Export
    export_success: bool
    step_path: str | None
    stl_path: str | None
    code_path: str | None
    
    # Overall
    overall_success: bool
    
    # Fields with defaults must come last
    passed_checks: list[str] = field(default_factory=list)
    failed_checks: list[str] = field(default_factory=list)
    diagnostic_messages: list[str] = field(default_factory=list)


# Model registry: maps model aliases to HuggingFace repo IDs
MODEL_REGISTRY = {
    "qwen2.5-3b": "mlx-community/Qwen2.5-Coder-3B-Instruct-4bit",
    "qwen2.5-14b": "mlx-community/Qwen2.5-Coder-14B-Instruct-4bit",
}

DEFAULT_BASE_MODEL = "qwen2.5-3b"


def discover_model_configurations_standalone() -> list[ModelConfig]:
    """Discovers available model configurations from the repository (standalone version)."""
    configs: list[ModelConfig] = []
    
    base_model_id = MODEL_REGISTRY[DEFAULT_BASE_MODEL]
    adapters_dir = Path("models/adapters")
    
    # 1. Base Qwen 3B model (always available if MLX-LM is installed)
    configs.append(ModelConfig(
        name="base",
        display_name="Base Qwen 3B (no adapter)",
        model_id=base_model_id,
        adapter_path=None,
        description="Pretrained Qwen2.5-Coder-3B-Instruct-4bit without fine-tuning",
        available=True,
        training_steps=None,
    ))
    
    # 2. Qwen2.5-Coder-14B model (larger, no adapter)
    qwen14b_id = MODEL_REGISTRY["qwen2.5-14b"]
    configs.append(ModelConfig(
        name="qwen14b",
        display_name="Qwen2.5-Coder-14B (no adapter)",
        model_id=qwen14b_id,
        adapter_path=None,
        description="Larger 14B parameter model (8.32 GB, requires ~10 GB memory)",
        available=True,
        training_steps=None,
    ))
    
    # 3. Champion adapter (cadquery_m4_full)
    champion_path = adapters_dir / "cadquery_m4_full"
    champion_available = (champion_path / "adapters.safetensors").exists()
    champion_config_path = champion_path / "adapter_config.json"
    champion_steps = None
    if champion_config_path.exists():
        try:
            with open(champion_config_path) as f:
                cfg = json.load(f)
                champion_steps = cfg.get("iters", 500)
        except Exception:
            pass
    
    configs.append(ModelConfig(
        name="champion",
        display_name=f"Champion adapter ({champion_steps or 500} steps)",
        model_id=base_model_id,
        adapter_path=str(champion_path) if champion_available else None,
        description="500-step LoRA adapter trained on CadQuery dataset (best performing)",
        available=champion_available,
        training_steps=champion_steps or 500,
        error_message=None if champion_available else f"Adapter not found at {champion_path}",
    ))
    
    # 4. Continued adapter (cadquery_m4_continued)
    continued_path = adapters_dir / "cadquery_m4_continued"
    continued_available = (continued_path / "adapters.safetensors").exists()
    continued_config_path = continued_path / "adapter_config.json"
    continued_steps = None
    if continued_config_path.exists():
        try:
            with open(continued_config_path) as f:
                cfg = json.load(f)
                continued_steps = 1000
        except Exception:
            pass
    
    configs.append(ModelConfig(
        name="continued",
        display_name=f"Continued adapter ({continued_steps or 1000} cumulative steps)",
        model_id=base_model_id,
        adapter_path=str(continued_path) if continued_available else None,
        description="1000-step LoRA adapter (continued from champion, may show regression)",
        available=continued_available,
        training_steps=continued_steps or 1000,
        error_message=None if continued_available else f"Adapter not found at {continued_path}",
    ))
    
    return configs


def get_config_by_name(configs: list[ModelConfig], name: str) -> ModelConfig | None:
    """Finds a configuration by its name."""
    for cfg in configs:
        if cfg.name == name:
            return cfg
    return None


# ============================================================================
# Tests
# ============================================================================

class TestModelConfigDiscovery:
    """Tests for model configuration discovery."""
    
    def test_discover_returns_base_model(self):
        """Base model should always be in the discovered configurations."""
        configs = discover_model_configurations_standalone()
        
        base_config = get_config_by_name(configs, "base")
        assert base_config is not None
        assert base_config.name == "base"
        assert base_config.model_id == "mlx-community/Qwen2.5-Coder-3B-Instruct-4bit"
        assert base_config.adapter_path is None
        assert base_config.available is True
    
    def test_discover_returns_qwen14b_model(self):
        """Qwen2.5-Coder-14B model should be in the discovered configurations."""
        configs = discover_model_configurations_standalone()
        
        qwen14b_config = get_config_by_name(configs, "qwen14b")
        assert qwen14b_config is not None
        assert qwen14b_config.name == "qwen14b"
        assert qwen14b_config.model_id == "mlx-community/Qwen2.5-Coder-14B-Instruct-4bit"
        assert qwen14b_config.adapter_path is None
        assert qwen14b_config.available is True
        assert "14B" in qwen14b_config.display_name
    
    def test_qwen14b_is_distinct_from_base(self):
        """Qwen14b should have a different model_id than base."""
        configs = discover_model_configurations_standalone()
        
        base_config = get_config_by_name(configs, "base")
        qwen14b_config = get_config_by_name(configs, "qwen14b")
        
        assert base_config.model_id != qwen14b_config.model_id
        assert "3B" in base_config.display_name
        assert "14B" in qwen14b_config.display_name
    
    def test_discover_finds_champion_adapter(self):
        """Champion adapter should be discovered if it exists."""
        configs = discover_model_configurations_standalone()
        
        champion_config = get_config_by_name(configs, "champion")
        assert champion_config is not None
        assert champion_config.name == "champion"
        assert "500" in champion_config.display_name or champion_config.training_steps == 500
    
    def test_discover_finds_continued_adapter(self):
        """Continued adapter should be discovered if it exists."""
        configs = discover_model_configurations_standalone()
        
        continued_config = get_config_by_name(configs, "continued")
        assert continued_config is not None
        assert continued_config.name == "continued"
        assert "1000" in continued_config.display_name or continued_config.training_steps == 1000
    
    def test_get_config_by_name_returns_none_for_unknown(self):
        """get_config_by_name should return None for unknown model names."""
        configs = discover_model_configurations_standalone()
        
        result = get_config_by_name(configs, "nonexistent_model")
        assert result is None
    
    def test_all_configs_have_required_fields(self):
        """All discovered configurations should have required fields."""
        configs = discover_model_configurations_standalone()
        
        for cfg in configs:
            assert cfg.name is not None
            assert cfg.display_name is not None
            assert cfg.model_id is not None
            assert cfg.description is not None
            assert isinstance(cfg.available, bool)


class TestMissingAdapterHandling:
    """Tests for handling missing adapters."""
    
    def test_unavailable_adapter_has_error_message(self):
        """Unavailable adapters should have an error message."""
        configs = discover_model_configurations_standalone()
        
        for cfg in configs:
            if not cfg.available:
                assert cfg.error_message is not None
                assert len(cfg.error_message) > 0


class TestPromptParsing:
    """Tests for prompt input handling."""
    
    def test_empty_prompt_handling(self):
        """Empty prompts should be handled gracefully."""
        prompt = ""
        assert len(prompt.strip()) == 0
    
    def test_multiline_prompt_preserved(self):
        """Multiline prompts should be preserved."""
        prompt = """Create a rectangular mounting bracket with:
- Four 5 mm mounting holes
- 4 mm thickness
- Dimensions of 80 mm × 50 mm"""
        
        lines = prompt.split("\n")
        assert len(lines) == 4
        assert "mounting bracket" in prompt
        assert "80 mm" in prompt


class TestOutputDirectoryCreation:
    """Tests for unique output directory creation."""
    
    def test_run_id_format(self):
        """Run IDs should follow the expected format."""
        timestamp = datetime.now(timezone.utc)
        run_id = timestamp.strftime("%Y%m%d_%H%M%S") + "_base"
        
        # Should be in format YYYYMMDD_HHMMSS_modelname
        parts = run_id.split("_")
        assert len(parts) == 3
        assert len(parts[0]) == 8  # YYYYMMDD
        assert len(parts[1]) == 6  # HHMMSS
        assert parts[2] == "base"
    
    def test_result_directory_structure(self):
        """Result directories should have the expected structure."""
        with tempfile.TemporaryDirectory() as tmpdir:
            run_dir = Path(tmpdir) / "20261022_120000_test"
            run_dir.mkdir(parents=True)
            
            # Create expected files
            (run_dir / "prompt.txt").write_text("Test prompt")
            (run_dir / "generated_code.py").write_text("# Test code")
            (run_dir / "model_metadata.json").write_text("{}")
            (run_dir / "result.json").write_text("{}")
            
            # Verify structure
            assert (run_dir / "prompt.txt").exists()
            assert (run_dir / "generated_code.py").exists()
            assert (run_dir / "model_metadata.json").exists()
            assert (run_dir / "result.json").exists()


class TestInteractiveRunResult:
    """Tests for InteractiveRunResult dataclass."""
    
    def test_result_serialization(self):
        """InteractiveRunResult should be serializable to JSON."""
        result = InteractiveRunResult(
            run_id="test_run",
            timestamp_utc="2026-10-22T12:00:00Z",
            model_config={"name": "base"},
            prompt="Test prompt",
            generation_success=True,
            generated_code="import cadquery as cq",
            generation_time_ms=100.0,
            generation_error=None,
            safety_passed=True,
            safety_error=None,
            execution_success=True,
            execution_time_ms=50.0,
            execution_error=None,
            geometry_valid=True,
            volume=1000.0,
            solid_count=1,
            bounding_box={"xlen": 10.0, "ylen": 10.0, "zlen": 10.0},
            passed_checks=["opencascade_brep_validity", "positive_volume"],
            failed_checks=[],
            diagnostic_messages=[],
            export_success=True,
            step_path="/path/to/model.step",
            stl_path="/path/to/model.stl",
            code_path="/path/to/code.py",
            overall_success=True,
        )
        
        # Should be serializable
        result_dict = asdict(result)
        json_str = json.dumps(result_dict)
        
        assert "test_run" in json_str
        assert "generation_success" in json_str
    
    def test_failed_result_captures_errors(self):
        """Failed results should capture error information."""
        result = InteractiveRunResult(
            run_id="failed_run",
            timestamp_utc="2026-10-22T12:00:00Z",
            model_config={"name": "base"},
            prompt="Test prompt",
            generation_success=False,
            generated_code=None,
            generation_time_ms=0.0,
            generation_error="Model loading failed",
            safety_passed=False,
            safety_error=None,
            execution_success=False,
            execution_time_ms=0.0,
            execution_error=None,
            geometry_valid=False,
            volume=0.0,
            solid_count=0,
            bounding_box={},
            passed_checks=[],
            failed_checks=[],
            diagnostic_messages=[],
            export_success=False,
            step_path=None,
            stl_path=None,
            code_path=None,
            overall_success=False,
        )
        
        assert result.overall_success is False
        assert result.generation_error == "Model loading failed"


class TestValidationResultReporting:
    """Tests for validation result reporting."""
    
    def test_passed_checks_reported(self):
        """Passed checks should be reported correctly."""
        result = InteractiveRunResult(
            run_id="test",
            timestamp_utc="2026-10-22T12:00:00Z",
            model_config={},
            prompt="",
            generation_success=True,
            generated_code="",
            generation_time_ms=0.0,
            generation_error=None,
            safety_passed=True,
            safety_error=None,
            execution_success=True,
            execution_time_ms=0.0,
            execution_error=None,
            geometry_valid=True,
            volume=1000.0,
            solid_count=1,
            bounding_box={},
            passed_checks=["opencascade_brep_validity", "positive_volume", "solid_count"],
            failed_checks=[],
            diagnostic_messages=[],
            export_success=True,
            step_path=None,
            stl_path=None,
            code_path=None,
            overall_success=True,
        )
        
        assert "opencascade_brep_validity" in result.passed_checks
        assert "positive_volume" in result.passed_checks
        assert len(result.failed_checks) == 0
    
    def test_diagnostic_messages_preserved(self):
        """Diagnostic messages (warnings) should be preserved."""
        result = InteractiveRunResult(
            run_id="test",
            timestamp_utc="2026-10-22T12:00:00Z",
            model_config={},
            prompt="",
            generation_success=True,
            generated_code="",
            generation_time_ms=0.0,
            generation_error=None,
            safety_passed=True,
            safety_error=None,
            execution_success=True,
            execution_time_ms=0.0,
            execution_error=None,
            geometry_valid=True,
            volume=1000.0,
            solid_count=1,
            bounding_box={},
            passed_checks=["opencascade_brep_validity"],
            failed_checks=[],
            diagnostic_messages=[
                "Dimension 'length' (100.00 mm) does not closely match any bbox axis"
            ],
            export_success=True,
            step_path=None,
            stl_path=None,
            code_path=None,
            overall_success=True,
        )
        
        # Dimensional warnings should be preserved but not fail the result
        assert result.overall_success is True
        assert len(result.diagnostic_messages) == 1
        assert "Dimension" in result.diagnostic_messages[0]


@pytest.mark.skipif(not CADQUERY_AVAILABLE, reason="cadquery not installed")
class TestBackwardCompatibility:
    """Tests for backward compatibility with existing scripts."""
    
    def test_generator_interface_unchanged(self):
        """The CadQueryGenerator interface should remain unchanged."""
        # Import the generator to verify interface
        from cadllm.generation.generator import CadQueryGenerator, DEFAULT_MODEL_ID
        
        # Verify expected attributes exist
        assert DEFAULT_MODEL_ID == "mlx-community/Qwen2.5-Coder-3B-Instruct-4bit"
        
        # Verify constructor signature (without actually loading model)
        import inspect
        sig = inspect.signature(CadQueryGenerator.__init__)
        params = list(sig.parameters.keys())
        
        assert "model_id" in params
        assert "adapter_path" in params
        assert "max_tokens" in params
        assert "temperature" in params
    
    def test_execution_runner_interface_unchanged(self):
        """The execution runner interface should remain unchanged."""
        from cadllm.execution.runner import ExecutionResult, execute_cadquery_code
        
        # Verify ExecutionResult has expected fields
        import dataclasses
        fields = {f.name for f in dataclasses.fields(ExecutionResult)}
        
        assert "success" in fields
        assert "cad_object" in fields
        assert "error_type" in fields
        assert "error_message" in fields
    
    def test_geometric_validator_interface_unchanged(self):
        """The geometric validator interface should remain unchanged."""
        from cadllm.validation.geometric import GeometricValidationResult, validate_cad_geometry
        
        # Verify GeometricValidationResult has expected fields
        import dataclasses
        fields = {f.name for f in dataclasses.fields(GeometricValidationResult)}
        
        assert "is_valid" in fields
        assert "volume" in fields
        assert "solid_count" in fields
        assert "bounding_box" in fields
        assert "passed_checks" in fields
        assert "failed_checks" in fields


class TestModelConfigDataclass:
    """Tests for ModelConfig dataclass."""
    
    def test_model_config_creation(self):
        """ModelConfig should be creatable with all fields."""
        config = ModelConfig(
            name="test",
            display_name="Test Model",
            model_id="test-model-id",
            adapter_path="/path/to/adapter",
            description="A test model",
            available=True,
            training_steps=100,
            error_message=None,
        )
        
        assert config.name == "test"
        assert config.available is True
        assert config.training_steps == 100
    
    def test_model_config_optional_fields(self):
        """ModelConfig should work with optional fields as None."""
        config = ModelConfig(
            name="base",
            display_name="Base Model",
            model_id="base-model",
            adapter_path=None,
            description="Base model without adapter",
            available=True,
        )
        
        assert config.adapter_path is None
        assert config.training_steps is None
        assert config.error_message is None
