# Agentic Module

## Overview

The **Agentic** module provides a framework for building and evaluating LangChain-based agents that use tools to complete tasks. It includes comprehensive tracking, DeepEval metrics evaluation, and LangSmith integration for observability.

## Purpose

This module enables:
- Building agents with multiple tools
- Tracking tool usage and execution
- Evaluating tool correctness and task completion
- Testing with checkpointer for state persistence
- Integrating with LangSmith for debugging

## Module Structure

```
agentic/
├── metrics/                    # DeepEval metrics evaluator
│   ├── __init__.py
│   └── evaluator.py           # DeepEvalMetricsEvaluator class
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
├── tools/                     # Agent tools
│   ├── __init__.py
│   └── agent_tools.py        # Tool definitions
├── state/                     # State management
│   ├── __init__.py
│   └── agent_state.py        # State definitions
├── example_tool_tracking.py   # Basic example
└── example_tool_tracking_langsmith.py  # LangSmith example
```

## Key Components

### 1. Agent Tools (`tools/agent_tools.py`)

Collection of tools available to the agent.

**Available Tools:**
- **web_search**: Search for information online
- **document_retrieval**: Retrieve documents by topic
- **calculator**: Safe mathematical calculations
- **email_sender**: Send email messages (simulated)
- **file_manager**: File operations (create, read, delete)

**Example:**
```python
from agentic.tools import get_all_tools

tools = get_all_tools()
for tool in tools:
    print(f"{tool.name}: {tool.description}")
```

**Adding Custom Tools:**
```python
from langchain_core.tools import tool

@tool
def my_custom_tool(param: str) -> str:
    """Description of what the tool does."""
    return f"Result for {param}"

# Add to get_all_tools() return list
```

### 2. Metrics Evaluator (`metrics/evaluator.py`)

Evaluates agent performance using three DeepEval metrics.

**Metrics:**
- **ToolCorrectnessMetric**: Evaluates if correct tools were used
- **TaskCompletionMetric**: Evaluates if task was completed
- **ArgumentCorrectnessMetric**: Evaluates if tool arguments were correct

**Usage:**
```python
from agentic.metrics import DeepEvalMetricsEvaluator
from deepeval.test_case import ToolCall

evaluator = DeepEvalMetricsEvaluator(
    tool_correctness_threshold=0.7,
    task_completion_threshold=0.7,
    argument_correctness_threshold=0.7
)

result = evaluator.evaluate(
    user_input="Calculate 15 * 8 + 25",
    actual_output="The result is 145",
    tool_calls_log=[...],
    expected_tools=[
        ToolCall(
            name="calculator",
            input_parameters={"expression": "15 * 8 + 25"}
        )
    ]
)

result.print_summary()
```

**Output:**
```
--- DeepEval Metrics ---
🎯 Tool Correctness: 1.00
   Reason: The agent correctly identified and used the calculator tool...

✅ Task Completion: 1.00
   Reason: The task was fully completed with correct result...

📝 Argument Correctness: 0.95
   Reason: Arguments were semantically correct and appropriate...
```

**MetricsResult Object:**
```python
result.tool_correctness_score    # 0.0 - 1.0
result.tool_correctness_reason   # Detailed explanation
result.task_completion_score     # 0.0 - 1.0
result.task_completion_reason    # Detailed explanation
result.argument_correctness_score # 0.0 - 1.0
result.argument_correctness_reason # Detailed explanation

# Export to dict
metrics_dict = result.to_dict()
```

### 3. LangSmith Tracker (`langsmith_tracking/tracker.py`)

Comprehensive LangSmith integration for observability.

**Features:**
- Session run management
- Tool execution logging
- Agent step tracking
- Trace URL generation
- Metrics export

**Usage:**
```python
from agentic.langsmith_tracking import (
    setup_langsmith_client,
    LangSmithTracker
)

# Setup
client = setup_langsmith_client("agentic-demo")
tracker = LangSmithTracker(client, "agentic-demo")

# Create run
run_id = tracker.create_session_run(
    name="agent_test",
    inputs={"user_input": "Calculate 5+3"}
)

# Log tool execution
tracker.log_tool_execution(
    parent_run_id=run_id,
    tool_name="calculator",
    inputs={"expression": "5+3"},
    outputs={"result": "8"}
)

# End run with metrics
tracker.end_session_run(
    run_id=run_id,
    outputs={
        "final_response": "Result is 8",
        "metrics": result.to_dict()
    }
)

# Get trace URL
url = tracker.get_trace_url(run_id)
print(f"View trace: {url}")
```

### 4. Graph Builder (`graph/builder.py`)

LangGraph-based agent workflow.

**Functions:**
- `create_checkpointed_graph()`: Creates agent with checkpointer
- `extract_tool_calls_from_checkpoint()`: Extracts tool call logs

**Usage:**
```python
from agentic.graph import create_checkpointed_graph
from langchain_core.messages import HumanMessage

app, checkpointer = create_checkpointed_graph()

initial_state = {
    "messages": [HumanMessage("Calculate 2+2")],
    "tool_calls_log": [],
    "execution_history": []
}

config = {"configurable": {"thread_id": "test_1"}}
result = app.invoke(initial_state, config)
```

### 5. State Management (`state/agent_state.py`)

Type-safe state for agent conversations.

**AgentState:**
```python
class AgentState(TypedDict):
    messages: Annotated[list, add_messages]
    tool_calls_log: list  # All tool calls with details
    execution_history: list  # Step-by-step execution log
```

### 6. Utilities (`utils/demo_helpers.py`)

Formatting functions for consistent output.

**Functions:**
- `print_scenario_header()`: Format test case headers
- `print_tool_calls_info()`: Display tool calls
- `print_execution_summary()`: Show execution results
- `print_demo_intro()`: Demo introduction
- `print_demo_complete()`: Completion message
- `print_langsmith_trace_url()`: Display trace URLs

## Examples

### Basic Tool Tracking

**File:** `example_tool_tracking.py`

Demonstrates:
- Agent with multiple tools
- Tool call tracking
- Checkpointer usage
- Metrics evaluation with detailed reasons

```bash
python agentic/example_tool_tracking.py
```

**Test Cases:**
1. Web search + file creation
2. Calculator + email sending
3. Document retrieval + file deletion

### LangSmith Integration

**File:** `example_tool_tracking_langsmith.py`

Demonstrates:
- LangSmith setup
- Tool execution logging
- Metrics export
- Trace URL generation

```bash
# Set API key
export LANGSMITH_API_KEY='your-key'

python agentic/example_tool_tracking_langsmith.py
```

## Configuration

Configure via environment variables:

```bash
# Required
OPENAI_API_KEY=your-key

# Optional
LANGSMITH_API_KEY=your-langsmith-key
DEFAULT_TEMPERATURE=0
DEFAULT_MAX_TOKENS=1000
```

## Argument Correctness

The `ArgumentCorrectnessMetric` requires `input_parameters` in expected tools:

```python
expected_tools = [
    ToolCall(
        name="calculator",
        input_parameters={"expression": "15 * 8 + 25"}
    )
]
```

The evaluator automatically converts tool calls log to include both `arguments` and `input_parameters`:

```python
ToolCall(
    name=tc['name'],
    arguments=tc.get('arguments', {}),
    input_parameters=tc.get('arguments', {}),  # Required!
    output=tc.get('result', '')
)
```

See [ARGUMENT_CORRECTNESS_FIX.md](../../agentic/ARGUMENT_CORRECTNESS_FIX.md) for details.

## Best Practices

1. **Define expected arguments**: Always specify `input_parameters` for metrics
2. **Use unique thread IDs**: Prevent state collision
3. **Track all tool calls**: Enable full logging
4. **Export to LangSmith**: For better debugging
5. **Handle errors**: Wrap agent calls in try-except

## Testing

Run basic example:

```bash
python agentic/example_tool_tracking.py
```

Run with LangSmith:

```bash
export LANGSMITH_API_KEY='your-key'
python agentic/example_tool_tracking_langsmith.py
```

## Troubleshooting

### Issue: ArgumentCorrectnessMetric returns 0.00

**Solution**: Use `input_parameters` instead of `input` in expected tools

```python
# Wrong
ToolCall(name="calculator", input={"expression": "..."})

# Correct
ToolCall(name="calculator", input_parameters={"expression": "..."})
```

### Issue: Tool not found

**Solution**: Ensure tool is added to `get_all_tools()` return list

### Issue: Checkpoint not saving

**Solution**: Pass config with unique thread_id

## API Reference

See individual module files for detailed API:
- [metrics/evaluator.py](../../agentic/metrics/evaluator.py)
- [langsmith_tracking/tracker.py](../../agentic/langsmith_tracking/tracker.py)
- [tools/agent_tools.py](../../agentic/tools/agent_tools.py)
- [graph/builder.py](../../agentic/graph/builder.py)

## Architecture

The module follows the same modular architecture as MCP tests:

```
Input → Graph → Tools → LLM → Response
  ↓        ↓       ↓      ↓       ↓
State  Checkpoint Track Metrics Export
```

## Related Documentation

- [MCP Tests](../mcp_tests/README.md)
- [RAG Metrics](../rag_metrics/README.md)
- [Core Modules](../core/README.md)
- [Refactoring Summary](../../agentic/REFACTORING_SUMMARY.md)
