"""
MCP Graph Nodes.

This module contains node functions for the MCP agent graph.
"""

import json
import logging
from typing import Dict, Any, Literal, Callable
from datetime import datetime

from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, AIMessage

from mcp_tests.state import MCPAgentState
from mcp_tests.prompts import create_system_prompt, create_continuation_prompt

logger = logging.getLogger("mcp-graph-nodes")


def create_agent_node(
    llm: ChatOpenAI,
    available_tools: list,
    call_mcp_tool_func: Callable,
    use_improved_prompt: bool = False
) -> Callable[[MCPAgentState], Dict[str, Any]]:
    """
    Create agent node function with MCP tool execution.

    This factory function creates a node that:
    1. Invokes LLM with system prompt
    2. Parses tool calls from LLM response
    3. Executes MCP tools
    4. Generates final response with tool results

    Args:
        llm: ChatOpenAI instance for LLM invocation
        available_tools: List of available MCP tools
        call_mcp_tool_func: Async function to call MCP tools
        use_improved_prompt: Whether to use improved system prompt

    Returns:
        Async agent node function that processes MCPAgentState

    Example:
        >>> llm = ChatOpenAI(model="gpt-3.5-turbo")
        >>> agent_node = create_agent_node(
        ...     llm=llm,
        ...     available_tools=tools,
        ...     call_mcp_tool_func=agent.call_mcp_tool,
        ...     use_improved_prompt=True
        ... )
        >>> # Use in graph
        >>> workflow.add_node("agent", agent_node)
    """

    async def agent_node(state: MCPAgentState) -> Dict[str, Any]:
        """
        Agent node that processes messages and executes MCP tools.

        Args:
            state: Current MCP agent state

        Returns:
            Updated state with new messages and interactions
        """
        # Get current state
        messages = state["messages"]
        mcp_interactions = state.get("mcp_interactions", [])
        execution_history = state.get("execution_history", [])

        # Create system prompt with tools description
        system_prompt_text = create_system_prompt(available_tools, use_improved_prompt)
        system_message = SystemMessage(content=system_prompt_text)

        # Prepare messages for LLM
        all_messages = [system_message] + messages

        # Get LLM response
        response = await llm.ainvoke(all_messages)
        response_content = response.content

        # Log execution step
        execution_step = {
            "step": len(execution_history) + 1,
            "action": "llm_response",
            "has_tool_calls": "TOOL_CALL:" in response_content,
            "timestamp": datetime.now().isoformat()
        }
        execution_history.append(execution_step)

        # Process tool calls
        # Support both "TOOL_CALL:tool_name:{json}" and "tool_name:{json}" formats
        has_tool_calls = "TOOL_CALL:" in response_content or any(
            f"{tool.name}:" in response_content and "{" in response_content
            for tool in available_tools
        )

        if has_tool_calls:
            new_messages = [response]

            # Extract all tool calls from response
            lines = response_content.split('\n')
            for line in lines:
                tool_name = None
                arguments_json = None

                # Try format 1: TOOL_CALL:tool_name:{"arg": "value"}
                if "TOOL_CALL:" in line:
                    tool_call_start = line.find("TOOL_CALL:")
                    if tool_call_start != -1:
                        tool_call_part = line[tool_call_start + len("TOOL_CALL:"):]
                        parts = tool_call_part.split(":", 1)
                        if len(parts) == 2:
                            tool_name = parts[0].strip()
                            arguments_json = parts[1].strip()

                # Try format 2: tool_name:{"arg": "value"} (without TOOL_CALL prefix)
                if tool_name is None:
                    for tool in available_tools:
                        pattern = f"{tool.name}:"
                        if pattern in line and "{" in line:
                            idx = line.find(pattern)
                            if idx != -1:
                                # Extract JSON part after tool_name:
                                json_start = line.find("{", idx)
                                if json_start != -1:
                                    tool_name = tool.name
                                    arguments_json = line[json_start:].strip()
                                    break

                if tool_name is None or arguments_json is None:
                    continue

                if not arguments_json:
                    logger.warning(f"Invalid tool call format: {line}")
                    continue

                try:
                    # Parse arguments
                    arguments = json.loads(arguments_json)

                    # Call MCP tool
                    result, result_text = await call_mcp_tool_func(tool_name, arguments)

                    # Record interaction
                    mcp_interaction = {
                        "name": tool_name,
                        "args": arguments,
                        "result": result,
                        "result_text": result_text,
                        "timestamp": datetime.now().isoformat()
                    }
                    mcp_interactions.append(mcp_interaction)

                    # Add result to messages
                    result_message = AIMessage(
                        content=f"Result of {tool_name}: {result_text}"
                    )
                    new_messages.append(result_message)

                    # Log tool execution
                    tool_step = {
                        "step": len(execution_history) + 1,
                        "action": f"tool_executed_{tool_name}",
                        "status": "success",
                        "timestamp": datetime.now().isoformat()
                    }
                    execution_history.append(tool_step)

                    logger.info(f"Tool {tool_name} executed successfully")

                except json.JSONDecodeError as e:
                    logger.error(f"Failed to parse tool arguments: {e}")
                    continue
                except Exception as e:
                    logger.error(f"Failed to execute tool {tool_name}: {e}")
                    # Log error step
                    error_step = {
                        "step": len(execution_history) + 1,
                        "action": f"tool_error_{tool_name}",
                        "status": "error",
                        "error": str(e),
                        "timestamp": datetime.now().isoformat()
                    }
                    execution_history.append(error_step)
                    continue

            # Create continuation prompt
            continuation_text = create_continuation_prompt(mcp_interactions)
            continuation_prompt = SystemMessage(content=continuation_text)

            # Get final response
            final_messages = all_messages + new_messages + [continuation_prompt]
            final_response = await llm.ainvoke(final_messages)
            new_messages.append(final_response)

            return {
                "messages": new_messages,
                "mcp_interactions": mcp_interactions,
                "execution_history": execution_history,
                "current_task": state.get("current_task")
            }

        # No tool calls - direct response
        return {
            "messages": [response],
            "mcp_interactions": mcp_interactions,
            "execution_history": execution_history,
            "current_task": state.get("current_task")
        }

    return agent_node


def should_continue(state: MCPAgentState) -> Literal["agent", "__end__"]:
    """
    Conditional edge function to determine if agent should continue.

    Checks if the last message contains tool calls (TOOL_CALL:).
    If yes, continues to agent node for another iteration.
    If no, ends the conversation.

    Args:
        state: Current MCP agent state

    Returns:
        "agent" to continue, "__end__" to finish

    Example:
        >>> state = {"messages": [AIMessage("Done")], ...}
        >>> decision = should_continue(state)
        >>> print(decision)  # "__end__"
        >>>
        >>> state = {"messages": [AIMessage("TOOL_CALL:calculator:...")], ...}
        >>> decision = should_continue(state)
        >>> print(decision)  # "agent"
    """
    messages = state["messages"]

    if not messages:
        return "__end__"

    last_message = messages[-1]

    # Check if last message contains tool calls
    if isinstance(last_message, AIMessage) and hasattr(last_message, 'content'):
        if "TOOL_CALL:" in last_message.content:
            return "agent"

    return "__end__"
