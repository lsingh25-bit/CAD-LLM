"""Inference engine for CadQuery generation using MLX-LM (Phase C.3).

Supports both base model inference and LoRA adapter inference.
"""

from __future__ import annotations

import re
from typing import Any

import mlx_lm

from cadllm.generation.prompt_builder import build_cadquery_prompt
from cadllm.requirements.schema import CadSpecification, Readiness

DEFAULT_MODEL_ID = "mlx-community/Qwen2.5-Coder-3B-Instruct-4bit"


class CadQueryGenerator:
    """Manages loading and generation for MLX-LM models."""

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        adapter_path: str | None = None,
        max_tokens: int = 512,
        temperature: float = 0.0,
    ) -> None:
        self.model_id = model_id
        self.adapter_path = adapter_path
        self.max_tokens = max_tokens
        self.temperature = temperature
        self._model: Any = None
        self._tokenizer: Any = None

    def _ensure_loaded(self) -> None:
        if self._model is None or self._tokenizer is None:
            self._model, self._tokenizer = mlx_lm.load(
                self.model_id,
                adapter_path=self.adapter_path,
            )

    def generate_code_from_prompt(self, prompt: str) -> str:
        """Generates CadQuery code from a text prompt."""
        self._ensure_loaded()

        messages = [
            {
                "role": "system",
                "content": (
                    "You are an expert CAD engineer. Generate clean, syntactically valid "
                    "CadQuery Python code that creates the requested 3D model. Assign the final "
                    "3D solid to `result`. Do not call cq.exporters.export()."
                ),
            },
            {"role": "user", "content": prompt},
        ]

        if hasattr(self._tokenizer, "apply_chat_template"):
            formatted_prompt = self._tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        else:
            formatted_prompt = prompt

        from mlx_lm.sample_utils import make_sampler
        sampler = make_sampler(temp=self.temperature)

        raw_output = mlx_lm.generate(
            self._model,
            self._tokenizer,
            prompt=formatted_prompt,
            max_tokens=self.max_tokens,
            sampler=sampler,
            verbose=False,
        )

        return self._extract_code(raw_output)

    def generate_code_from_spec(self, spec: CadSpecification) -> str:
        """Builds prompt from specification and generates CadQuery code."""
        if spec.readiness() != Readiness.READY_FOR_GENERATION:
            raise ValueError(
                f"Specification is not ready for generation (status={spec.readiness()})"
            )
        prompt = build_cadquery_prompt(spec)
        return self.generate_code_from_prompt(prompt)

    @staticmethod
    def _extract_code(raw_text: str) -> str:
        """Extracts Python code from model output, handling markdown blocks."""
        # Check for ```python ... ```
        match = re.search(r"```(?:python)?\s*\n(.*?)\n```", raw_text, re.DOTALL)
        if match:
            return match.group(1).strip()

        # If raw text starts with or contains CadQuery code
        lines = []
        in_code = False
        for line in raw_text.splitlines():
            if "import cadquery as cq" in line or "cq.Workplane" in line or in_code:
                in_code = True
                if line.strip() == "```":
                    break
                lines.append(line)

        if lines:
            return "\n".join(lines).strip()

        return raw_text.strip()
