"""
LLM model names configuration.

This module provides an enum of supported LLM models for DeepEval metrics.
"""
from enum import Enum


class ModelName(str, Enum):
    """Supported LLM models for evaluation."""

    GPT_4O = "gpt-4o"
    GPT_4_TURBO = "gpt-4-turbo"
    GPT_4 = "gpt-4"
    GPT_35_TURBO = "gpt-3.5-turbo"
    O1_PREVIEW = "o1-preview"
    O1_MINI = "o1-mini"

    def __str__(self) -> str:
        """Return the model name string."""
        return self.value


# Backward compatibility
class Models:
    """
    Legacy class for backward compatibility.

    Deprecated: Use ModelName enum instead.
    """
    gpt_4o = ModelName.GPT_4O.value
    gpt_4_turbo = ModelName.GPT_4_TURBO.value
    gpt_4 = ModelName.GPT_4.value
    o1_preview = ModelName.O1_PREVIEW.value
    o1_mini = ModelName.O1_MINI.value