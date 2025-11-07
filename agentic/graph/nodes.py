"""
Graph Nodes Module.

This module contains node functions for the agent graph:
- agent_node_with_logging: Main agent node with LLM and tool execution
- tool_execution_node: Dedicated node for tool execution
- should_continue: Conditional edge function

Each node processes the agent state and returns updated state.
"""
from typing import Literal
from langchain_openai import ChatOpenAI
from langchain_core.messages import ToolMessage, AIMessage
from agentic.state import AgentState
from agentic.tools import get_all_tools


def agent_node_with_logging(state: AgentState) -> AgentState:
    """
    Main agent node with LLM invocation and tool execution.

    This node:
    1. Invokes LLM with current messages
    2. If LLM requests tools, executes them
    3. Gets final response after tool execution
    4. Logs all steps in execution history

    Args:
        state: Current agent state

    Returns:
        Updated agent state with new messages and logs

    Example:
        >>> state = {"messages": [HumanMessage("Calculate 2+2")], ...}
        >>> new_state = agent_node_with_logging(state)
        >>> # new_state contains LLM response and tool execution results
    """
    # Initialize LLM with tools
    llm = ChatOpenAI(temperature=0, model="gpt-3.5-turbo")
    tools = get_all_tools()
    llm_with_tools = llm.bind_tools(tools)

    # Get current state
    messages = state["messages"]
    tool_calls_log = state.get("tool_calls_log", [])
    execution_history = state.get("execution_history", [])

    # Invoke LLM
    response = llm_with_tools.invoke(messages)

    # Log execution step
    execution_step = {
        "step": len(execution_history) + 1,
        "action": "llm_response",
        "has_tool_calls": bool(response.tool_calls),
        "tool_calls_count": len(response.tool_calls) if response.tool_calls else 0
    }
    execution_history.append(execution_step)

    # If LLM requests tools
    if response.tool_calls:
        new_messages = [response]

        # Execute each tool
        for tool_call in response.tool_calls:
            # Log tool call details
            tool_call_info = {
                "id": tool_call["id"],
                "name": tool_call["name"],
                "arguments": tool_call.get("args", {}),
                "timestamp": len(tool_calls_log) + 1,
                "execution_step": len(execution_history)
            }

            # Execute tool
            tool_name = tool_call["name"]
            tool_args = tool_call["args"]

            # Find and invoke tool
            tool_result = None
            for tool in tools:
                if tool.name == tool_name:
                    try:
                        # Execute tool
                        tool_result = tool.invoke(tool_args)
                        tool_call_info["result"] = str(tool_result)
                        tool_call_info["status"] = "success"

                        # Add tool result to messages
                        tool_message = ToolMessage(
                            content=str(tool_result),
                            tool_call_id=tool_call["id"]
                        )
                        new_messages.append(tool_message)

                    except Exception as e:
                        # Handle tool execution error
                        tool_call_info["result"] = f"Error: {e}"
                        tool_call_info["status"] = "error"

                        tool_message = ToolMessage(
                            content=f"Tool execution error: {e}",
                            tool_call_id=tool_call["id"]
                        )
                        new_messages.append(tool_message)
                    break

            # Add to log
            tool_calls_log.append(tool_call_info)

        # Generate final response after tool execution
        all_messages = messages + new_messages
        final_response = llm.invoke(all_messages)

        # Log final step
        final_step = {
            "step": len(execution_history) + 1,
            "action": "final_response",
            "tools_executed": len([
                tc for tc in tool_calls_log
                if tc.get("timestamp", 0) > len(execution_history) - 1
            ])
        }
        execution_history.append(final_step)

        return {
            "messages": new_messages + [final_response],
            "tool_calls_log": tool_calls_log,
            "execution_history": execution_history
        }

    # No tool calls - direct response
    final_step = {
        "step": len(execution_history) + 1,
        "action": "direct_response",
        "tools_executed": 0
    }
    execution_history.append(final_step)

    return {
        "messages": [response],
        "tool_calls_log": tool_calls_log,
        "execution_history": execution_history
    }


def tool_execution_node(state: AgentState) -> AgentState:
    """
    Dedicated node for tool execution (alternative to combined node).

    This is a simplified version that only handles tool execution,
    separate from LLM invocation.

    Args:
        state: Current agent state

    Returns:
        Updated agent state with tool results
    """
    # This is a placeholder for a separate tool execution node
    # Can be implemented if you want to separate LLM and tool execution
    return state


def should_continue(state: AgentState) -> Literal["agent", "__end__"]:
    """
    Conditional edge function to determine if agent should continue.

    Checks if the last message contains tool calls.
    If yes, continues to agent node for another iteration.
    If no, ends the conversation.

    Args:
        state: Current agent state

    Returns:
        "agent" to continue, "__end__" to finish

    Example:
        >>> state = {"messages": [AIMessage("Done", tool_calls=[])]}
        >>> decision = should_continue(state)
        >>> print(decision)  # "__end__"
    """
    last_message = state["messages"][-1]

    # If last message is from AI and has tool calls, continue
    if isinstance(last_message, AIMessage) and last_message.tool_calls:
        return "agent"

    # Otherwise, end the conversation
    return "__end__"
