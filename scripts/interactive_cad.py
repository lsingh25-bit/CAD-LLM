#!/usr/bin/env python3
"""Interactive CLI for testing CAD models and LoRA adapters.

This script provides a terminal-based interface for:
- Selecting available model configurations (base model, champion adapter, continued adapter)
- Entering arbitrary natural-language CAD prompts
- Generating CadQuery code using the selected model
- Running the full validation pipeline (AST safety, execution, geometry validation)
- Exporting STEP/STL artifacts
- Saving all results and artifacts to uniquely named run directories

Usage:
    python scripts/interactive_cad.py
    python scripts/interactive_cad.py --list-models
    python scripts/interactive_cad.py --model champion
    python scripts/interactive_cad.py --prompt "Create a 40 mm cylindrical spacer"
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cadllm.execution.runner import ExecutionResult, execute_cadquery_code
from cadllm.export.exporter import ExportResult, export_cad_model
from cadllm.validation.geometric import GeometricValidationResult, validate_cad_geometry


# ============================================================================
# Model Configuration Discovery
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


# Model registry: maps model aliases to HuggingFace repo IDs
MODEL_REGISTRY = {
    "qwen2.5-3b": "mlx-community/Qwen2.5-Coder-3B-Instruct-4bit",
    "qwen2.5-14b": "mlx-community/Qwen2.5-Coder-14B-Instruct-4bit",
}

# Default base model for adapters (must match adapter training)
DEFAULT_BASE_MODEL = "qwen2.5-3b"


def discover_model_configurations() -> list[ModelConfig]:
    """Discovers available model configurations from the repository."""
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
        available=True,  # Assume available; will fail at load time if not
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
        available=True,  # Assume available; will fail at load time if not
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
                # This adapter was resumed from 500 steps and trained 500 more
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
    
    # 5. Discover any other adapters in the directory
    if adapters_dir.exists():
        for adapter_dir in adapters_dir.iterdir():
            if adapter_dir.is_dir() and adapter_dir.name not in ["cadquery_m4_full", "cadquery_m4_continued", ".gitkeep"]:
                adapter_file = adapter_dir / "adapters.safetensors"
                is_available = adapter_file.exists()
                
                # Skip preflight adapters (they're for testing, not generation)
                if "preflight" in adapter_dir.name:
                    continue
                
                # Skip smoke_pilot (it's a 10-step test adapter)
                if adapter_dir.name == "smoke_pilot":
                    continue
                
                configs.append(ModelConfig(
                    name=adapter_dir.name,
                    display_name=f"Custom adapter: {adapter_dir.name}",
                    model_id=base_model_id,
                    adapter_path=str(adapter_dir) if is_available else None,
                    description=f"Custom adapter at {adapter_dir}",
                    available=is_available,
                    error_message=None if is_available else f"Adapter not found at {adapter_dir}",
                ))
    
    return configs


def get_config_by_name(configs: list[ModelConfig], name: str) -> ModelConfig | None:
    """Finds a configuration by its name."""
    for cfg in configs:
        if cfg.name == name:
            return cfg
    return None


# ============================================================================
# Interactive Run Result
# ============================================================================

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
    passed_checks: list[str]
    failed_checks: list[str]
    diagnostic_messages: list[str]
    
    # Export
    export_success: bool
    step_path: str | None
    stl_path: str | None
    code_path: str | None
    
    # Overall
    overall_success: bool


# ============================================================================
# Generation and Pipeline Execution
# ============================================================================

class InteractiveCADTester:
    """Manages model loading and CAD generation for interactive testing."""
    
    def __init__(self) -> None:
        self._generator: Any = None
        self._current_config: ModelConfig | None = None
    
    def load_model(self, config: ModelConfig) -> bool:
        """Loads a model configuration. Returns True on success."""
        if not config.available:
            print(f"\n❌ Error: {config.error_message}")
            return False
        
        # Check if we need to reload
        if self._current_config and self._current_config.name == config.name:
            print(f"✓ Model '{config.display_name}' already loaded")
            return True
        
        # Unload previous model to free memory
        if self._generator is not None:
            print("Unloading previous model...")
            self._generator = None
            self._current_config = None
        
        print(f"\nLoading model: {config.display_name}")
        print(f"  Base model: {config.model_id}")
        if config.adapter_path:
            print(f"  Adapter: {config.adapter_path}")
        
        try:
            from cadllm.generation.generator import CadQueryGenerator
            
            start_time = time.perf_counter()
            self._generator = CadQueryGenerator(
                model_id=config.model_id,
                adapter_path=config.adapter_path,
                max_tokens=768,  # Match benchmark settings
                temperature=0.0,  # Greedy decoding for reproducibility
            )
            # Trigger actual model loading
            self._generator._ensure_loaded()
            load_time = time.perf_counter() - start_time
            
            print(f"✓ Model loaded in {load_time:.2f}s")
            self._current_config = config
            return True
            
        except Exception as e:
            print(f"\n❌ Failed to load model: {e}")
            self._generator = None
            self._current_config = None
            return False
    
    def generate_and_validate(
        self,
        prompt: str,
        output_root: str = "outputs/interactive",
    ) -> InteractiveRunResult:
        """Generates CAD code from prompt and runs full validation pipeline."""
        
        if self._generator is None or self._current_config is None:
            raise RuntimeError("No model loaded. Call load_model() first.")
        
        # Create unique run ID
        timestamp = datetime.now(timezone.utc)
        run_id = timestamp.strftime("%Y%m%d_%H%M%S") + "_" + self._current_config.name
        timestamp_utc = timestamp.strftime("%Y-%m-%dT%H:%M:%SZ")
        
        # Initialize result with defaults
        result = InteractiveRunResult(
            run_id=run_id,
            timestamp_utc=timestamp_utc,
            model_config={
                "name": self._current_config.name,
                "display_name": self._current_config.display_name,
                "model_id": self._current_config.model_id,
                "adapter_path": self._current_config.adapter_path,
                "training_steps": self._current_config.training_steps,
            },
            prompt=prompt,
            generation_success=False,
            generated_code=None,
            generation_time_ms=0.0,
            generation_error=None,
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
        
        # Step 1: Generate code
        print("\n[1/4] Generating CadQuery code...")
        try:
            gen_start = time.perf_counter()
            generated_code = self._generator.generate_code_from_prompt(prompt)
            gen_time = (time.perf_counter() - gen_start) * 1000
            
            result.generation_success = True
            result.generated_code = generated_code
            result.generation_time_ms = gen_time
            print(f"     ✓ Code generated in {gen_time:.0f}ms")
            
        except Exception as e:
            result.generation_error = str(e)
            print(f"     ❌ Generation failed: {e}")
            self._save_result(result, output_root)
            return result
        
        # Step 2: Execute code (includes AST safety checks)
        print("[2/4] Executing code (with safety checks)...")
        try:
            exec_result = execute_cadquery_code(generated_code)
            result.execution_time_ms = exec_result.execution_time_ms
            
            if exec_result.error_type == "SecurityValidationError":
                result.safety_passed = False
                result.safety_error = exec_result.error_message
                print(f"     ❌ Safety check failed: {exec_result.error_message}")
                self._save_result(result, output_root)
                return result
            
            result.safety_passed = True
            
            if not exec_result.success:
                result.execution_error = f"{exec_result.error_type}: {exec_result.error_message}"
                print(f"     ❌ Execution failed: {result.execution_error}")
                self._save_result(result, output_root)
                return result
            
            result.execution_success = True
            print(f"     ✓ Execution succeeded in {exec_result.execution_time_ms:.0f}ms")
            
        except Exception as e:
            result.execution_error = str(e)
            print(f"     ❌ Execution error: {e}")
            self._save_result(result, output_root)
            return result
        
        # Step 3: Validate geometry
        print("[3/4] Validating geometry...")
        try:
            geom_result = validate_cad_geometry(exec_result.cad_object, spec=None)
            
            result.geometry_valid = geom_result.is_valid
            result.volume = geom_result.volume
            result.solid_count = geom_result.solid_count
            result.bounding_box = geom_result.bounding_box
            result.passed_checks = geom_result.passed_checks
            result.failed_checks = geom_result.failed_checks
            result.diagnostic_messages = geom_result.diagnostic_messages
            
            if geom_result.is_valid:
                print(f"     ✓ Geometry valid (volume: {geom_result.volume:.2f} mm³, solids: {geom_result.solid_count})")
            else:
                print(f"     ❌ Geometry invalid: {'; '.join(geom_result.failed_checks)}")
                self._save_result(result, output_root)
                return result
                
        except Exception as e:
            result.diagnostic_messages.append(f"Validation error: {e}")
            print(f"     ❌ Validation error: {e}")
            self._save_result(result, output_root)
            return result
        
        # Step 4: Export STEP/STL
        print("[4/4] Exporting STEP/STL...")
        try:
            export_result = export_cad_model(
                cad_obj=exec_result.cad_object,
                export_id=run_id,
                raw_code=generated_code,
                validation_result=geom_result,
                output_root=output_root,
            )
            
            result.export_success = True
            result.step_path = export_result.step_path
            result.stl_path = export_result.stl_path
            result.code_path = export_result.code_path
            print(f"     ✓ Exported to {output_root}/")
            
        except Exception as e:
            result.diagnostic_messages.append(f"Export error: {e}")
            print(f"     ❌ Export error: {e}")
            self._save_result(result, output_root)
            return result
        
        # All steps passed
        result.overall_success = True
        self._save_result(result, output_root)
        return result
    
    def _save_result(self, result: InteractiveRunResult, output_root: str) -> None:
        """Saves the run result to a JSON file."""
        root = Path(output_root)
        
        # Create run-specific directory
        run_dir = root / result.run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        
        # Save prompt
        prompt_path = run_dir / "prompt.txt"
        with open(prompt_path, "w", encoding="utf-8") as f:
            f.write(result.prompt)
        
        # Save generated code if available
        if result.generated_code:
            code_path = run_dir / "generated_code.py"
            with open(code_path, "w", encoding="utf-8") as f:
                f.write(result.generated_code)
        
        # Save model metadata
        meta_path = run_dir / "model_metadata.json"
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(result.model_config, f, indent=2)
        
        # Save full result
        result_path = run_dir / "result.json"
        with open(result_path, "w", encoding="utf-8") as f:
            json.dump(asdict(result), f, indent=2, default=str)
        
        print(f"\n📁 Results saved to: {run_dir}/")


# ============================================================================
# Interactive CLI
# ============================================================================

def print_banner() -> None:
    """Prints the CLI banner."""
    print("""
========================================
       CAD LLM INTERACTIVE TESTER
========================================
""")


def print_model_menu(configs: list[ModelConfig]) -> None:
    """Prints the model selection menu."""
    print("\nAvailable configurations:\n")
    for i, cfg in enumerate(configs, 1):
        status = "✓" if cfg.available else "✗"
        print(f"  [{i}] {status} {cfg.display_name}")
        print(f"      {cfg.description}")
        if not cfg.available and cfg.error_message:
            print(f"      ⚠️  {cfg.error_message}")
        print()


def get_multiline_prompt() -> str:
    """Gets a multiline prompt from the user."""
    print("\nEnter your CAD prompt (type ':end' on a new line to finish):\n")
    lines = []
    while True:
        try:
            line = input()
            if line.strip() == ":end":
                break
            lines.append(line)
        except EOFError:
            break
    return "\n".join(lines).strip()


def print_result_summary(result: InteractiveRunResult) -> None:
    """Prints a compact summary of the run result."""
    print("\n" + "=" * 50)
    print("CAD GENERATION RESULT")
    print("=" * 50)
    
    print(f"Model:          {result.model_config.get('display_name', 'Unknown')}")
    print(f"Run ID:         {result.run_id}")
    print()
    
    # Status indicators
    def status(passed: bool, label: str) -> str:
        return f"{'✓ PASS' if passed else '✗ FAIL'}: {label}"
    
    print(status(result.generation_success, "Code generation"))
    print(status(result.safety_passed, "Safety checks"))
    print(status(result.execution_success, "Execution"))
    print(status(result.geometry_valid, "Geometry validation"))
    print(status(result.export_success, "STEP/STL export"))
    print()
    
    # Geometry details if available
    if result.geometry_valid:
        print(f"Volume:         {result.volume:.2f} mm³")
        print(f"Solid count:    {result.solid_count}")
        if result.bounding_box:
            bbox = result.bounding_box
            print(f"Bounding box:   {bbox.get('xlen', 0):.1f} × {bbox.get('ylen', 0):.1f} × {bbox.get('zlen', 0):.1f} mm")
    
    # Warnings (dimensional diagnostics)
    if result.diagnostic_messages:
        print("\nWarnings:")
        for msg in result.diagnostic_messages:
            print(f"  ⚠️  {msg}")
    
    # Artifacts
    if result.overall_success:
        print("\nArtifacts:")
        if result.step_path:
            print(f"  STEP: {result.step_path}")
        if result.stl_path:
            print(f"  STL:  {result.stl_path}")
        if result.code_path:
            print(f"  Code: {result.code_path}")
    
    # Errors
    if not result.overall_success:
        print("\nFailure details:")
        if result.generation_error:
            print(f"  Generation: {result.generation_error}")
        if result.safety_error:
            print(f"  Safety: {result.safety_error}")
        if result.execution_error:
            print(f"  Execution: {result.execution_error}")
        if result.failed_checks:
            print(f"  Failed checks: {', '.join(result.failed_checks)}")
    
    print("=" * 50)


def run_interactive_session(
    initial_model: str | None = None,
    initial_prompt: str | None = None,
) -> None:
    """Runs the interactive CLI session."""
    print_banner()
    
    # Discover available configurations
    configs = discover_model_configurations()
    
    tester = InteractiveCADTester()
    current_config: ModelConfig | None = None
    
    # Handle initial model selection
    if initial_model:
        cfg = get_config_by_name(configs, initial_model)
        if cfg:
            if tester.load_model(cfg):
                current_config = cfg
        else:
            print(f"❌ Unknown model: {initial_model}")
            print("Available models:", ", ".join(c.name for c in configs))
            return
    
    # Handle initial prompt
    if initial_prompt and current_config:
        result = tester.generate_and_validate(initial_prompt)
        print_result_summary(result)
        return
    
    # Main interactive loop
    while True:
        # Model selection
        if current_config is None:
            print_model_menu(configs)
            
            try:
                choice = input("Select a model [1-{}] (or 'q' to quit): ".format(len(configs))).strip()
            except (EOFError, KeyboardInterrupt):
                print("\n\nGoodbye!")
                return
            
            if choice.lower() == 'q':
                print("\nGoodbye!")
                return
            
            try:
                idx = int(choice) - 1
                if 0 <= idx < len(configs):
                    cfg = configs[idx]
                    if tester.load_model(cfg):
                        current_config = cfg
                    continue
                else:
                    print("Invalid selection. Please try again.")
                    continue
            except ValueError:
                print("Invalid input. Please enter a number.")
                continue
        
        # Prompt input
        prompt = get_multiline_prompt()
        
        if not prompt:
            print("Empty prompt. Please try again.")
            continue
        
        # Generate and validate
        result = tester.generate_and_validate(prompt)
        print_result_summary(result)
        
        # Show generated code
        if result.generated_code:
            print("\n--- Generated Code ---")
            print(result.generated_code)
            print("--- End Code ---\n")
        
        # Post-run menu
        while True:
            print("\nWhat would you like to do?")
            print("  [1] Try another prompt with the same model")
            print("  [2] Select another model configuration")
            print("  [3] Exit")
            
            try:
                choice = input("\nSelect [1-3]: ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\n\nGoodbye!")
                return
            
            if choice == '1':
                break  # Continue with same model
            elif choice == '2':
                current_config = None
                break  # Go back to model selection
            elif choice == '3' or choice.lower() == 'q':
                print("\nGoodbye!")
                return
            else:
                print("Invalid selection. Please try again.")


def list_models() -> None:
    """Lists available model configurations and exits."""
    configs = discover_model_configurations()
    
    print("\nAvailable Model Configurations:")
    print("-" * 60)
    
    for cfg in configs:
        status = "✓ Available" if cfg.available else "✗ Not available"
        print(f"\nName: {cfg.name}")
        print(f"  Display: {cfg.display_name}")
        print(f"  Model ID: {cfg.model_id}")
        print(f"  Adapter: {cfg.adapter_path or 'None'}")
        print(f"  Status: {status}")
        if cfg.training_steps:
            print(f"  Training steps: {cfg.training_steps}")
        if cfg.error_message:
            print(f"  Error: {cfg.error_message}")


def main() -> None:
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Interactive CLI for testing CAD models and LoRA adapters",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python scripts/interactive_cad.py
  python scripts/interactive_cad.py --list-models
  python scripts/interactive_cad.py --model champion
  python scripts/interactive_cad.py --model base --prompt "Create a 40 mm cylindrical spacer"
        """,
    )
    
    parser.add_argument(
        "--list-models",
        action="store_true",
        help="List available model configurations and exit",
    )
    
    # Get available model names for choices
    available_models = [cfg.name for cfg in discover_model_configurations()]
    
    parser.add_argument(
        "--model",
        type=str,
        choices=available_models,
        help=f"Model configuration to use ({', '.join(available_models)})",
    )
    
    parser.add_argument(
        "--prompt",
        type=str,
        help="CAD prompt to generate (requires --model)",
    )
    
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=768,
        help="Maximum tokens for generation (default: 768)",
    )
    
    args = parser.parse_args()
    
    if args.list_models:
        list_models()
        return
    
    if args.prompt and not args.model:
        parser.error("--prompt requires --model to be specified")
    
    run_interactive_session(
        initial_model=args.model,
        initial_prompt=args.prompt,
    )


if __name__ == "__main__":
    main()
