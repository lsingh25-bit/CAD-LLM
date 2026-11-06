"""Generation module for CadQuery code generation.

Imports are lazy to avoid requiring mlx_lm when only using prompt utilities.
"""

from __future__ import annotations

__all__ = [
    "CadQueryGenerator",
    "DEFAULT_MODEL_ID",
    "build_cadquery_prompt",
]


def __getattr__(name: str):
    """Lazy import to avoid loading mlx_lm when not needed."""
    if name == "CadQueryGenerator" or name == "DEFAULT_MODEL_ID":
        from .generator import CadQueryGenerator, DEFAULT_MODEL_ID
        if name == "CadQueryGenerator":
            return CadQueryGenerator
        return DEFAULT_MODEL_ID
    elif name == "build_cadquery_prompt":
        from .prompt_builder import build_cadquery_prompt
        return build_cadquery_prompt
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
