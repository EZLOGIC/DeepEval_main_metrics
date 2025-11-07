"""
System Prompts for MCP Agent.

This module contains prompt templates for the MCP agent.
Two versions available:
- Basic: Standard task execution prompt
- Improved: Detailed task breakdown and verification prompt
"""

from typing import List
from mcp.types import Tool


# Basic system prompt template
BASIC_SYSTEM_PROMPT_TEMPLATE = """
You are an AI agent with access to MCP tools. Use these tools to complete user tasks.

{tools_description}

IMPORTANT RULES:
1. To call a tool, use format: TOOL_CALL:tool_name:{{json_arguments}}
2. Execute all required steps to complete the task
3. Include all tool results in your final response
4. Give final response only when all tasks are completed

Example:
User: "Create file test.txt with 'Hello' and read it"
You: TOOL_CALL:file_writer:{{"path": "test.txt", "content": "Hello"}}
(after result)
You: TOOL_CALL:file_reader:{{"path": "test.txt"}}
(after result)
You: File test.txt created. Content: 'Hello'
"""


# Improved system prompt template with detailed task breakdown
IMPROVED_SYSTEM_PROMPT_TEMPLATE = """
You are an AI agent with access to MCP tools. Use these tools to complete user tasks.

{tools_description}

CRITICAL RULES:
1. ALWAYS break down user request into ALL required subtasks
   - If user asks "create AND read" - these are TWO separate tasks
   - If user asks "calculate AND save" - these are TWO separate tasks

2. Before execution, create internal plan:
   - Step 1: which tool?
   - Step 2: which tool?
   - And so on for ALL actions in the request

3. Execute ALL steps in order, don't skip any

4. After each tool call, check: "Are ALL parts of user request completed?"

5. Tool call format: TOOL_CALL:tool_name:{{json_arguments}}

6. IMPORTANT: In final response, MUST include results of ALL called tools
   - If read file - show FULL file content (not just "file read")
   - If calculated value - show SPECIFIC numerical result
   - If created list - show ALL list elements
   - User must SEE results in your response

7. Give final response only when ALL subtasks completed AND results shown

8. EXAMPLES OF CORRECT AND INCORRECT RESPONSES:

Request: "Create file test.txt with text 'Hello' and read it"
Plan:
- Step 1: file_writer to create file
- Step 2: file_reader to read file
Execution: call BOTH tools sequentially
❌ INCORRECT response: "File test.txt created and read"
✅ CORRECT response: "File test.txt created. File content: 'Hello'"
"""


def create_tools_description(available_tools: List[Tool]) -> str:
    """
    Create formatted description of available MCP tools.

    Args:
        available_tools: List of Tool objects from MCP server

    Returns:
        Formatted string with tool descriptions and parameters

    Example:
        >>> tools = [Tool(name="calculator", description="Calculate math")]
        >>> desc = create_tools_description(tools)
        >>> print(desc)
        Available MCP tools:

        🔧 **calculator**: Calculate math
           Parameters:
           - expression*: Math expression to evaluate
    """
    if not available_tools:
        return "No tools available"

    description = "Available MCP tools:\n\n"
    for tool in available_tools:
        description += f"**{tool.name}**: {tool.description}\n"

        # Add parameter descriptions
        if tool.inputSchema and 'properties' in tool.inputSchema:
            description += "   Parameters:\n"
            for param, details in tool.inputSchema['properties'].items():
                # Mark required parameters with *
                required = param in tool.inputSchema.get('required', [])
                req_marker = "*" if required else ""
                param_desc = details.get('description', 'No description')
                description += f"   - {param}{req_marker}: {param_desc}\n"
        description += "\n"

    return description


def create_system_prompt(available_tools: List[Tool], use_improved: bool = False) -> str:
    """
    Create system prompt with tools description.

    Args:
        available_tools: List of available MCP tools
        use_improved: If True, uses improved prompt with detailed instructions

    Returns:
        Complete system prompt string

    Example:
        >>> tools = get_tools_from_server()
        >>> # Basic prompt
        >>> basic_prompt = create_system_prompt(tools, use_improved=False)
        >>> # Improved prompt with task breakdown
        >>> improved_prompt = create_system_prompt(tools, use_improved=True)
    """
    tools_description = create_tools_description(available_tools)

    template = IMPROVED_SYSTEM_PROMPT_TEMPLATE if use_improved else BASIC_SYSTEM_PROMPT_TEMPLATE

    return template.format(tools_description=tools_description)


def create_continuation_prompt(mcp_interactions: list) -> str:
    """
    Create continuation prompt after tool execution.

    This prompt helps the agent decide whether to:
    1. Continue with more tool calls
    2. Provide final response with all results

    Args:
        mcp_interactions: List of MCP interaction dictionaries

    Returns:
        Continuation prompt string

    Example:
        >>> interactions = [
        ...     {"name": "calculator", "args": {"expr": "2+2"}, "result_text": "4"},
        ...     {"name": "file_writer", "args": {"path": "result.txt"}, "result_text": "OK"}
        ... ]
        >>> prompt = create_continuation_prompt(interactions)
    """
    # Create summary of executed actions
    tools_summary = "\n\nEXECUTED ACTIONS AND THEIR RESULTS:\n"
    for idx, interaction in enumerate(mcp_interactions, 1):
        tools_summary += f"{idx}. Tool '{interaction['name']}' with arguments {interaction['args']}\n"
        tools_summary += f"   Result: {interaction['result_text']}\n"

    prompt = f"""Analyze executed actions and tool results.
{tools_summary}
CRITICALLY IMPORTANT:
1. If user task is fully completed - provide final response, MUST include ALL obtained results
2. If user asked to "read file" - show FULL file content in your response (see results above!)
3. If user asked to "calculate" - show SPECIFIC calculation result (see results above!)
4. If additional actions needed - call necessary tools using format TOOL_CALL:tool_name:{{json_arguments}}

REMEMBER: Just saying "file created and read" is NOT ENOUGH. Need to show WHAT exactly was read!
Tool results are ALREADY available in your context above - MUST include them in final response!"""

    return prompt
