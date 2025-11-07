"""
Graph Builder Module.

This module contains functions to build and compile the agent graph
with checkpointer support for state persistence.
"""
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from typing import Tuple, Any
from agentic.state import AgentState
from agentic.graph.nodes import agent_node_with_logging, should_continue


def build_agent_graph(with_checkpointer: bool = True) -> Tuple[Any, Any]:
    """
    Build and compile the agent graph.

    This function creates a LangGraph workflow with:
    - Agent node for LLM and tool execution
    - Conditional edges for conversation flow
    - Optional checkpointer for state persistence

    Args:
        with_checkpointer: If True, adds MemorySaver checkpointer for state persistence

    Returns:
        Tuple of (compiled_graph, checkpointer)
        checkpointer will be None if with_checkpointer=False

    Example:
        >>> # Build graph with checkpointer
        >>> graph, checkpointer = build_agent_graph(with_checkpointer=True)
        >>>
        >>> # Run graph
        >>> config = {"configurable": {"thread_id": "1"}}
        >>> result = graph.invoke({"messages": [...]}, config)

    Graph Structure:
        START -> agent -> [should_continue?]
                           ├─> agent (if tool calls present)
                           └─> END (if no tool calls)
    """
    # Create checkpointer if requested
    checkpointer = MemorySaver() if with_checkpointer else None

    # Create workflow
    workflow = StateGraph(AgentState)

    # Add agent node
    workflow.add_node("agent", agent_node_with_logging)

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


def create_checkpointed_graph() -> Tuple[Any, MemorySaver]:
    """
    Create agent graph with checkpointer (convenience function).

    This is a wrapper around build_agent_graph that always
    includes a checkpointer.

    Returns:
        Tuple of (compiled_graph, checkpointer)

    Example:
        >>> app, checkpointer = create_checkpointed_graph()
        >>> config = {"configurable": {"thread_id": "conversation_1"}}
        >>> result = app.invoke({"messages": [HumanMessage("Hello")]}, config)
    """
    return build_agent_graph(with_checkpointer=True)


def extract_tool_calls_from_checkpoint(checkpointer: MemorySaver, config: dict) -> Tuple[list, list]:
    """
    Extract tool calls and execution history from checkpoint.

    This function retrieves the saved state from the checkpointer
    and extracts tool tracking information.

    Args:
        checkpointer: MemorySaver instance with saved state
        config: Configuration dict with thread_id

    Returns:
        Tuple of (tool_calls_log, execution_history)
        Returns empty lists if extraction fails

    Example:
        >>> app, checkpointer = create_checkpointed_graph()
        >>> config = {"configurable": {"thread_id": "1"}}
        >>> # ... run graph ...
        >>> tool_calls, history = extract_tool_calls_from_checkpoint(checkpointer, config)
        >>> print(f"Executed {len(tool_calls)} tools")
    """
    try:
        # Get state from checkpoint
        checkpoint_data = checkpointer.get(config)

        if checkpoint_data and "channel_values" in checkpoint_data:
            state = checkpoint_data["channel_values"]

            # Extract tool calls and execution history
            tool_calls_log = state.get("tool_calls_log", [])
            execution_history = state.get("execution_history", [])

            return tool_calls_log, execution_history

    except Exception as e:
        print(f"Error extracting from checkpoint: {e}")

    return [], []
