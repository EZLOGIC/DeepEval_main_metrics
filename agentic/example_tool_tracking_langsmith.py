"""
Tool Tracking with LangSmith Integration Example.

This example demonstrates how to:
1. Set up LangSmith tracking for the agentic module
2. Track tool calls in LangSmith
3. Evaluate with DeepEval metrics
4. View traces in LangSmith UI

The agent uses LangChain tools (web_search, calculator, email, etc.)
and logs all interactions to LangSmith for observability.

Requires:
- LangSmith package: pip install langsmith
- LANGSMITH_API_KEY environment variable
"""

import sys
import os
import logging
from pathlib import Path

# Add parent directory to path to import local agentic module
sys.path.insert(0, str(Path(__file__).parent.parent))

# Configure encoding for Windows
os.environ['PYTHONIOENCODING'] = 'utf-8'
os.environ['TERM'] = 'dumb'

from langchain_core.messages import HumanMessage
from deepeval.test_case import ToolCall

# Import modular components
from agentic.graph.builder import create_checkpointed_graph, extract_tool_calls_from_checkpoint
from agentic.tools import get_all_tools
from agentic.metrics import DeepEvalMetricsEvaluator
from agentic.langsmith_tracking import setup_langsmith_client, LangSmithTracker, get_langsmith_trace_url
from agentic.utils import (
    print_scenario_header,
    print_execution_summary,
    print_demo_intro,
    print_demo_complete,
    print_langsmith_trace_url
)

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("agentic-langsmith-example")


def run_with_langsmith_tracking(
    test_case: dict,
    app,
    checkpointer,
    tracker: LangSmithTracker = None
):
    """
    Run test case with LangSmith tracking.

    Args:
        test_case: Test case dictionary
        app: LangGraph application
        checkpointer: Checkpointer instance
        tracker: LangSmith tracker (optional)

    Returns:
        Tuple of (response, tool_calls_log, execution_history, run_id)
    """
    # Create LangSmith run
    run_id = None
    if tracker:
        run_id = tracker.create_session_run(
            name=f"agentic_test_{test_case['name']}",
            inputs={"user_input": test_case['input']},
            run_type="chain"
        )

    # Create unique thread ID
    thread_id = f"test_{test_case['name'].replace(' ', '_').lower()}"
    config = {"configurable": {"thread_id": thread_id}}

    # Initial state
    initial_state = {
        "messages": [HumanMessage(content=test_case['input'])],
        "tool_calls_log": [],
        "execution_history": []
    }

    try:
        # Run agent
        logger.info(f"⏳ Running test: {test_case['name']}")
        result = app.invoke(initial_state, config)

        # Extract tool calls from checkpoint
        tool_calls_log, execution_history = extract_tool_calls_from_checkpoint(
            checkpointer,
            config
        )

        # Log each tool call to LangSmith
        if tracker and run_id:
            for tool_call in tool_calls_log:
                tracker.log_tool_execution(
                    parent_run_id=run_id,
                    tool_name=tool_call['name'],
                    inputs=tool_call.get('arguments', {}),
                    outputs={"result": tool_call.get('result', 'N/A')}
                )

        # Get final response
        final_message = result['messages'][-1]
        response = final_message.content

        return response, tool_calls_log, execution_history, run_id

    except Exception as e:
        logger.error(f"❌ Error running test: {e}")
        import traceback
        traceback.print_exc()
        return f"Error: {e}", [], [], run_id


def run_langsmith_demo():
    """
    Run tool tracking with LangSmith demonstration.

    This function:
    1. Sets up LangSmith tracking
    2. Runs test cases with tool tracking
    3. Logs all tool calls to LangSmith
    4. Evaluates with DeepEval metrics
    5. Provides trace URLs
    """
    print_demo_intro(
        "🚀 AGENTIC TOOL TRACKING WITH LANGSMITH",
        [
            "1. LangChain tool usage tracking",
            "2. LangSmith integration for observability",
            "3. DeepEval metrics evaluation",
            "4. Trace URLs for debugging"
        ]
    )

    # Setup LangSmith
    print("\n🔧 Setting up LangSmith...")
    client = setup_langsmith_client("agentic-tools-demo")

    if not client:
        print("⚠️  LangSmith not configured. Set LANGSMITH_API_KEY to enable tracking.")
        print("   Running without LangSmith tracking...\n")
        tracker = None
    else:
        tracker = LangSmithTracker(client, "agentic-tools-demo")
        print("✅ LangSmith tracking enabled\n")

    # Display available tools
    print("Available Tools:")
    tools = get_all_tools()
    for tool in tools:
        print(f"  - {tool.name}: {tool.description}")

    print("\n" + "=" * 80)

    # Define test cases
    test_cases = [
        {
            "name": "web_search_and_file",
            "input": "Search for Python best practices and save findings to file",
            "expected_tools": [
                ToolCall(name="web_search", input_parameters={"query": "Python best practices"}),
                ToolCall(name="file_manager", input_parameters={"action": "create", "filename": "findings.txt"})
            ],
        },
        {
            "name": "calculation_and_email",
            "input": "Calculate 157 * 89 + 234 and email the result to test@example.com",
            "expected_tools": [
                ToolCall(name="calculator", input_parameters={"expression": "157 * 89 + 234"}),
                ToolCall(name="email_sender", input_parameters={"recipient": "test@example.com"})
            ],
        },
        {
            "name": "multi_tool_workflow",
            "input": "Search for machine learning resources, calculate 2^10, and create a summary file",
            "expected_tools": [
                ToolCall(name="web_search", input_parameters={"query": "machine learning resources"}),
                ToolCall(name="calculator", input_parameters={"expression": "2^10"}),
                ToolCall(name="file_manager", input_parameters={"action": "create", "filename": "summary.txt"})
            ],
        }
    ]

    # Initialize metrics evaluator
    evaluator = DeepEvalMetricsEvaluator(
        tool_correctness_threshold=0.7,
        task_completion_threshold=0.7,
        argument_correctness_threshold=0.7
    )

    # Create graph and checkpointer once
    app, checkpointer = create_checkpointed_graph()

    for i, test_case in enumerate(test_cases, 1):
        print_scenario_header(i, test_case['name'], test_case['input'])
        print(f"Expected Tools: {[tool.name for tool in test_case['expected_tools']]}")

        # Run with LangSmith tracking
        response, tool_calls_log, execution_history, run_id = run_with_langsmith_tracking(
            test_case,
            app,
            checkpointer,
            tracker
        )

        # Display execution summary
        print_execution_summary(response, tool_calls_log, execution_history)

        # Show LangSmith trace URL
        if tracker and run_id:
            trace_url = tracker.get_trace_url(run_id)
            print_langsmith_trace_url(trace_url)

        # Evaluate with DeepEval metrics
        print(f"\nEvaluating with DeepEval metrics...")
        try:
            metrics_result = evaluator.evaluate(
                user_input=test_case['input'],
                actual_output=response,
                tool_calls_log=tool_calls_log,
                expected_tools=test_case['expected_tools']
            )

            # Print metrics summary
            metrics_result.print_summary()

            # Update LangSmith run with metrics
            if tracker and run_id:
                # Get formatted tool details
                tool_details = evaluator.get_tool_details(tool_calls_log)

                tracker.end_session_run(
                    run_id=run_id,
                    outputs={
                        "final_response": response,
                        "tools_used": [tc['name'] for tc in tool_calls_log],
                        "tool_details": tool_details,
                        "total_tool_calls": len(tool_calls_log),
                        "metrics": metrics_result.to_dict()
                    }
                )

        except Exception as e:
            logger.error(f"❌ Error evaluating metrics: {e}")
            import traceback
            traceback.print_exc()

            # Close run even if metrics evaluation failed
            if tracker and run_id:
                tracker.end_session_run(
                    run_id=run_id,
                    outputs={
                        "final_response": response,
                        "error": str(e)
                    }
                )

    print_demo_complete(with_langsmith=bool(tracker))


if __name__ == "__main__":
    # Check for LangSmith API key
    if not os.getenv('LANGSMITH_API_KEY'):
        print("\n" + "=" * 80)
        print("💡 TIP: Set LANGSMITH_API_KEY for full LangSmith tracking:")
        print("   export LANGSMITH_API_KEY='your-api-key'")
        print("\n   Demo will run with basic tracking if not set.")
        print("=" * 80 + "\n")

    run_langsmith_demo()
