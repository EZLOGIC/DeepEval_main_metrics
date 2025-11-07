"""
MCP Graph Builder.

This module contains functions to build and compile the MCP agent graph.
"""

from typing import Tuple, Any, Callable
from langgraph.graph import StateGraph
from langgraph.checkpoint.memory import MemorySaver

from mcp_tests.state import MCPAgentState
from mcp_tests.graph.nodes import should_continue


def build_mcp_graph(
    agent_node: Callable,
    with_checkpointer: bool = True
) -> Tuple[Any, Any]:
    """
    Build and compile the MCP agent graph.

    This function creates a LangGraph workflow with:
    - Agent node for LLM and MCP tool execution
    - Conditional edges for conversation flow
    - Optional checkpointer for state persistence

    Args:
        agent_node: Agent node function (created by create_agent_node)
        with_checkpointer: If True, adds MemorySaver checkpointer

    Returns:
        Tuple of (compiled_graph, checkpointer)
        checkpointer will be None if with_checkpointer=False

    Example:
        >>> from mcp_tests.graph.nodes import create_agent_node
        >>> agent_node = create_agent_node(llm, tools, call_tool_func)
        >>> graph, checkpointer = build_mcp_graph(agent_node, with_checkpointer=True)
        >>>
        >>> # Run graph
        >>> config = {"configurable": {"thread_id": "conversation_1"}}
        >>> result = await graph.ainvoke(initial_state, config)

    Graph Structure:
        START -> agent -> [should_continue?]
                           ├─> agent (if tool calls present)
                           └─> END (if no tool calls)
    """
    # Create checkpointer if requested
    checkpointer = MemorySaver() if with_checkpointer else None

    # Create workflow
    workflow = StateGraph(MCPAgentState)

    # Add agent node
    workflow.add_node("agent", agent_node)

    # Set entry point
    workflow.set_entry_point("agent")

    # Add conditional edges
    # If agent returns tool calls, loop back to agent
    # Otherwise, end the conversation
    workflow.add_conditional_edges("agent", should_continue)

    # Compile graph
    if checkpointer:
        compiled_graph = workflow.compile(checkpointer=checkpointer)
    else:
        compiled_graph = workflow.compile()

    return compiled_graph, checkpointer


def extract_from_checkpoint(checkpointer: MemorySaver, config: dict) -> Tuple[list, list]:
    """
    Extract MCP interactions and execution history from checkpoint.

    This function retrieves the saved state from the checkpointer
    and extracts tracking information.

    Args:
        checkpointer: MemorySaver instance with saved state
        config: Configuration dict with thread_id

    Returns:
        Tuple of (mcp_interactions, execution_history)
        Returns empty lists if extraction fails

    Example:
        >>> config = {"configurable": {"thread_id": "conversation_1"}}
        >>> # ... run graph ...
        >>> interactions, history = extract_from_checkpoint(checkpointer, config)
        >>> print(f"Executed {len(interactions)} MCP tools")
    """
    try:
        # Get state from checkpoint
        checkpoint_data = checkpointer.get(config)

        if checkpoint_data and "channel_values" in checkpoint_data:
            state = checkpoint_data["channel_values"]

            # Extract MCP interactions and execution history
            mcp_interactions = state.get("mcp_interactions", [])
            execution_history = state.get("execution_history", [])

            return mcp_interactions, execution_history

    except Exception as e:
        import logging
        logger = logging.getLogger("mcp-graph-builder")
        logger.error(f"Error extracting from checkpoint: {e}")

    return [], []
