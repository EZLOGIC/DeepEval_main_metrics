"""
MCP Module - Model Context Protocol Agent with DeepEval Integration.

This module provides a modular framework for creating and evaluating
MCP agents with tool usage tracking and LangSmith integration.

Package Structure:
    - state: Agent state type definitions (MCPAgentState)
    - prompts: System prompt templates (basic and improved)
    - graph: Graph nodes and builder functions
    - langsmith: LangSmith tracking integration (optional)
    - agent: Main MCPAgent class

Quick Start:
    >>> from mcp_tests import MCPAgent
    >>> from mcp_tests.langsmith import setup_langsmith_client, LangSmithTracker
    >>>
    >>> # Basic usage
    >>> agent = MCPAgent(
    ...     server_command=["python", "mcp_server.py"],
    ...     model_name="gpt-3.5-turbo"
    ... )
    >>> await agent.connect()
    >>>
    >>> # Process request
    >>> response, state = await agent.process_request(
    ...     "Create file test.txt with 'Hello'",
    ...     thread_id="conversation_1"
    ... )
    >>>
    >>> # With LangSmith tracking
    >>> client = setup_langsmith_client("mcp-project")
    >>> tracker = LangSmithTracker(client, "mcp-project")
    >>> agent = MCPAgent(
    ...     server_command=["python", "mcp_server.py"],
    ...     langsmith_tracker=tracker,
    ...     use_improved_prompt=True
    ... )

Components:
    State:
        - MCPAgentState: TypedDict with messages, mcp_interactions, execution_history

    Prompts:
        - create_system_prompt: Create system prompt with tools
        - create_continuation_prompt: Create continuation prompt
        - BASIC_SYSTEM_PROMPT_TEMPLATE: Basic task execution prompt
        - IMPROVED_SYSTEM_PROMPT_TEMPLATE: Detailed task breakdown prompt

    Graph:
        - create_agent_node: Create agent node for graph
        - should_continue: Conditional edge function
        - build_mcp_graph: Build and compile graph
        - extract_from_checkpoint: Extract tracking data

    LangSmith:
        - LangSmithTracker: Tracker for LangSmith logging
        - setup_langsmith_client: Setup LangSmith client
        - get_langsmith_trace_url: Get trace URL

    Agent:
        - MCPAgent: Main agent class with all features
"""

# Import main components for convenient access
from mcp_tests.state import MCPAgentState
from mcp_tests.prompts import (
    create_system_prompt,
    create_continuation_prompt,
    BASIC_SYSTEM_PROMPT_TEMPLATE,
    IMPROVED_SYSTEM_PROMPT_TEMPLATE
)
from mcp_tests.graph import (
    create_agent_node,
    should_continue,
    build_mcp_graph,
    extract_from_checkpoint
)
from mcp_tests.langsmith_tracking import (
    LangSmithTracker,
    setup_langsmith_client,
    get_langsmith_trace_url
)
from mcp_tests.agent import MCPAgent

__version__ = "1.0.0"

__all__ = [
    # State
    'MCPAgentState',

    # Prompts
    'create_system_prompt',
    'create_continuation_prompt',
    'BASIC_SYSTEM_PROMPT_TEMPLATE',
    'IMPROVED_SYSTEM_PROMPT_TEMPLATE',

    # Graph components
    'create_agent_node',
    'should_continue',
    'build_mcp_graph',
    'extract_from_checkpoint',

    # LangSmith
    'LangSmithTracker',
    'setup_langsmith_client',
    'get_langsmith_trace_url',

    # Main agent
    'MCPAgent',
]
