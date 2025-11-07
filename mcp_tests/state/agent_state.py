"""
MCP Agent State Definition.

This module defines the state structure for the MCP agent,
including conversation messages, MCP interactions, and execution history.
"""

from typing import Dict, List, Any, Optional, Annotated, TypedDict
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class MCPAgentState(TypedDict):
    """
    State type for MCP agent with full interaction tracking.

    Attributes:
        messages: Conversation messages (Human, AI, System)
                 Uses add_messages operator to append messages
        mcp_interactions: History of all MCP tool calls
                         Each interaction contains: name, args, result, result_text, timestamp
        execution_history: Step-by-step execution log
                          Each step contains: step number, action, status, timestamp
        current_task: Current task being processed (optional)

    Example:
        >>> state: MCPAgentState = {
        ...     "messages": [HumanMessage("Create file test.txt")],
        ...     "mcp_interactions": [],
        ...     "execution_history": [],
        ...     "current_task": "Create file test.txt"
        ... }

    State Flow:
        messages: [HumanMessage] -> [HumanMessage, AIMessage, AIMessage, ...]
        mcp_interactions: [] -> [{name, args, result, ...}, ...]
        execution_history: [] -> [{step, action, status, ...}, ...]
    """
    messages: Annotated[List[BaseMessage], add_messages]
    mcp_interactions: List[Dict[str, Any]]
    execution_history: List[Dict[str, Any]]
    current_task: Optional[str]
