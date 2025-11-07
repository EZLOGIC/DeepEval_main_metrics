"""
Agentic Module - Tool Tracking and Agent Evaluation.

This module provides a modular framework for creating and evaluating
LLM agents with tool usage tracking.

Package Structure:
    - tools: Tool definitions (web_search, calculator, email, etc.)
    - state: Agent state type definitions
    - graph: Graph nodes and builder functions
    - example_tool_tracking.py: Complete usage example

Quick Start:
    >>> from agentic.graph import create_checkpointed_graph
    >>> from langchain_core.messages import HumanMessage
    >>>
    >>> # Create agent graph
    >>> app, checkpointer = create_checkpointed_graph()
    >>>
    >>> # Run agent
    >>> result = app.invoke({
    ...     "messages": [HumanMessage("Calculate 2+2")],
    ...     "tool_calls_log": [],
    ...     "execution_history": []
    ... }, config={"configurable": {"thread_id": "1"}})

Components:
    Tools:
        - web_search: Search information online
        - document_retrieval: Retrieve documents
        - calculator: Safe mathematical calculations
        - email_sender: Send emails
        - file_manager: File operations

    State:
        - AgentState: TypedDict with messages, tool_calls_log, execution_history

    Graph:
        - agent_node_with_logging: Main agent node
        - should_continue: Conditional edge function
        - build_agent_graph: Graph builder
        - extract_tool_calls_from_checkpoint: Extract tracking data
"""

# Import main components for convenient access
from agentic.tools import get_all_tools
from agentic.state import AgentState
from agentic.graph import (
    agent_node_with_logging,
    should_continue,
    build_agent_graph,
    create_checkpointed_graph,
    extract_tool_calls_from_checkpoint
)

__version__ = "1.0.0"

__all__ = [
    # Tools
    'get_all_tools',

    # State
    'AgentState',

    # Graph components
    'agent_node_with_logging',
    'should_continue',
    'build_agent_graph',
    'create_checkpointed_graph',
    'extract_tool_calls_from_checkpoint',
]
