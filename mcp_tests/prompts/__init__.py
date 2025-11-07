"""
MCP Prompts Module.

This module contains system prompt templates for the MCP agent.
"""

from mcp_tests.prompts.system_prompts import (
    create_system_prompt,
    create_continuation_prompt,
    BASIC_SYSTEM_PROMPT_TEMPLATE,
    IMPROVED_SYSTEM_PROMPT_TEMPLATE
)

__all__ = [
    'create_system_prompt',
    'create_continuation_prompt',
    'BASIC_SYSTEM_PROMPT_TEMPLATE',
    'IMPROVED_SYSTEM_PROMPT_TEMPLATE'
]
