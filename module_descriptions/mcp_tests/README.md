# MCP Tests Module

## Overview

The **MCP Tests** module provides a comprehensive framework for testing and evaluating MCP (Model Context Protocol) server interactions using DeepEval metrics. It implements a modular architecture for tracking tool calls, managing state, and integrating with LangSmith for observability.

## Purpose

This module enables:
- Testing MCP server implementations
- Evaluating tool call correctness and task completion
- Tracking multi-turn conversations with checkpointing
- Integrating with LangSmith for debugging and tracing
- Measuring performance with custom DeepEval metrics

## Module Structure

```
mcp_tests/
├── metrics/                    # DeepEval metrics for MCP evaluation
│   ├── __init__.py
│   └── evaluator.py           # MCPMetricsEvaluator class
├── langsmith_tracking/        # LangSmith integration
│   ├── __init__.py
│   └── tracker.py             # LangSmithTracker class
├── utils/                     # Helper utilities
│   ├── __init__.py
│   └── demo_helpers.py        # Display formatting functions
├── graph/                     # Agent graph components
│   ├── __init__.py
│   ├── builder.py            # Graph construction
│   └── nodes.py              # Graph node functions
├── state/                     # State management
│   ├── __init__.py
│   └── agent_state.py        # State definitions
├── prompts/                   # System prompts
│   ├── __init__.py
│   └── system_prompts.py     # Prompt templates
├── agent.py                   # MCPAgent main class
├── mcp_server_fixed.py        # Example MCP server
├── example_checkpointer.py    # Basic example
└── example_langsmith.py       # LangSmith integration example
```

## Key Components

### 1. MCPAgent (`agent.py`)

Main agent class for interacting with MCP servers.

**Features:**
- Connects to MCP servers via stdio
- Manages conversation state with checkpointing
- Tracks all tool interactions
- Supports LangSmith integration
- Provides improved prompting strategies

**Usage:**
```python
from mcp_tests.agent import MCPAgent

agent = MCPAgent(
    server_command=["python", "mcp_server.py"],
    model_name="gpt-3.5-turbo",
    use_improved_prompt=True
)

await agent.connect()
response, state = await agent.process_request(
    "Calculate 5 + 3",
    thread_id="test_1"
)
```

### 2. Metrics Evaluator (`metrics/evaluator.py`)

Specialized evaluator for MCP interactions using custom DeepEval metrics.

**Metrics:**
- **TaskCompletionMetric**: Evaluates if the task was completed
- **MultiTurnMetric**: Assesses multi-turn conversation quality
- **MCPUseMetric**: Measures effectiveness of MCP tool usage

**Usage:**
```python
from mcp_tests.metrics import MCPMetricsEvaluator

evaluator = MCPMetricsEvaluator(
    mcp_server={
        "name": "calculator",
        "tools": [{"name": "add"}, {"name": "multiply"}]
    }
)

result = evaluator.evaluate(
    user_input="Calculate 5 + 3",
    response="The result is 8",
    mcp_interactions=[...]
)

result.print_summary()
```

**Output:**
```
--- DeepEval Metrics ---
✅ Task Completion: 1.00
   Reason: Task was fully completed...
🔄 Multi-turn Score: 0.85
   Reason: Conversation flow was good...
🔧 MCP Use Score: 1.00
   Reason: MCP tools were used correctly...
```

### 3. LangSmith Tracker (`langsmith_tracking/tracker.py`)

Integration with LangSmith for tracing and observability.

**Features:**
- Session run management
- Tool execution logging
- Automatic trace URL generation
- Metrics export to LangSmith

**Usage:**
```python
from mcp_tests.langsmith_tracking import (
    setup_langsmith_client,
    LangSmithTracker
)

client = setup_langsmith_client("my-project")
tracker = LangSmithTracker(client, "my-project")

run_id = tracker.create_session_run(
    name="test_run",
    inputs={"query": "test"}
)

tracker.log_tool_call(
    parent_run_id=run_id,
    tool_name="calculator",
    inputs={"a": 5, "b": 3},
    outputs={"result": 8}
)

tracker.end_session_run(run_id, outputs={...})
url = tracker.get_trace_url(run_id)
```

### 4. State Management (`state/agent_state.py`)

Type-safe state management for agent conversations.

**AgentState:**
```python
class AgentState(TypedDict):
    messages: Annotated[list, add_messages]
    mcp_interactions: list
    execution_history: list
```

### 5. Graph Builder (`graph/builder.py`)

LangGraph-based workflow construction.

**Features:**
- Checkpointer integration
- Conditional routing
- State persistence
- Tool execution tracking

### 6. Utilities (`utils/demo_helpers.py`)

Display formatting functions for consistent output.

**Functions:**
- `print_scenario_header()`: Format test headers
- `print_checkpoint_info()`: Display checkpoint data
- `print_demo_intro()`: Show demo introduction
- `print_demo_complete()`: Completion message
- `print_langsmith_trace_url()`: Display trace URLs

## Examples

### Basic Tool Tracking

**File:** `example_checkpointer.py`

Demonstrates:
- Basic MCP server connection
- Tool call tracking
- Checkpoint management
- Metrics evaluation

```bash
python mcp_tests/example_checkpointer.py
```

### LangSmith Integration

**File:** `example_langsmith.py`

Demonstrates:
- LangSmith setup
- Tool call logging
- Metrics export
- Trace URL generation

```bash
# Set API key first
export LANGSMITH_API_KEY='your-key'

python mcp_tests/example_langsmith.py
```

## Configuration

Configure via environment variables:

```bash
# LangSmith (optional)
LANGSMITH_API_KEY=your-key

# OpenAI
OPENAI_API_KEY=your-key

# MCP Server path (optional)
MCP_SERVER_PATH=/path/to/mcp_server.py
```

## Custom Metrics

The module uses three custom DeepEval metrics:

### TaskCompletionMetric

Evaluates whether the agent completed the user's task.

**Criteria:**
- Task requirements met
- Correct final answer
- No missing steps

### MultiTurnMetric

Assesses multi-turn conversation quality.

**Criteria:**
- Context maintenance
- Coherent responses
- Appropriate follow-ups

### MCPUseMetric

Measures MCP tool usage effectiveness.

**Criteria:**
- Correct tools used
- Proper tool parameters
- Efficient tool usage

## Best Practices

1. **Use improved prompts**: Set `use_improved_prompt=True` for better results
2. **Track all interactions**: Enable full logging for debugging
3. **Use unique thread IDs**: Prevent state collision
4. **Export metrics to LangSmith**: For better observability
5. **Handle errors gracefully**: Always await disconnect

## Testing

Run all MCP tests:

```bash
pytest mcp_tests/ -v
```

Run specific example:

```bash
python mcp_tests/example_checkpointer.py
python mcp_tests/example_langsmith.py
```

## Troubleshooting

### Issue: MCP server connection fails

**Solution**: Check server command and ensure MCP server is executable

### Issue: Checkpoint not saving

**Solution**: Verify unique thread_id is passed in config

### Issue: LangSmith not logging

**Solution**: Ensure LANGSMITH_API_KEY is set and client is initialized

## API Reference

See individual module files for detailed API documentation:
- [metrics/evaluator.py](../../mcp_tests/metrics/evaluator.py)
- [langsmith_tracking/tracker.py](../../mcp_tests/langsmith_tracking/tracker.py)
- [agent.py](../../mcp_tests/agent.py)

## Related Documentation

- [Agentic Module](../agentic/README.md)
- [RAG Metrics](../rag_metrics/README.md)
- [Core Modules](../core/README.md)
