"""
Agent State Module.

This module defines the state structure for the agent graph.
The state tracks messages, tool calls, and execution history.
"""
from typing import Annotated, TypedDict, List, Dict, Any
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    """
    Agent state for tracking conversation and tool usage.

    This state is passed through the agent graph and contains:
    - messages: List of conversation messages (user, assistant, tool)
    - tool_calls_log: Detailed log of all tool invocations
    - execution_history: History of execution steps

    Attributes:
        messages: List of BaseMessage objects with automatic message aggregation
        tool_calls_log: List of dictionaries containing tool call details
        execution_history: List of dictionaries containing execution steps

    Example:
        >>> state: AgentState = {
        ...     "messages": [],
        ...     "tool_calls_log": [],
        ...     "execution_history": []
        ... }
    """
    # Messages with automatic aggregation using add_messages reducer
    messages: Annotated[List[BaseMessage], add_messages]

    # Detailed log of tool calls with information about each invocation
    tool_calls_log: List[Dict[str, Any]]

    # Execution history tracking each step in the agent workflow
    execution_history: List[Dict[str, Any]]
