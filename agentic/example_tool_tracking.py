"""
Tool Tracking with Checkpointer Example.

This example demonstrates how to:
1. Create an agent graph with checkpointer
2. Track tool calls and execution history
3. Evaluate agent performance with DeepEval metrics

The agent can use multiple tools (web_search, calculator, email, etc.)
and the checkpointer saves the conversation state.
"""
import sys
import os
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
from agentic.utils import (
    print_scenario_header,
    print_execution_summary,
    print_demo_intro,
    print_demo_complete
)


def run_tool_tracking_demo():
    """
    Run tool tracking demonstration with test cases.

    This function:
    1. Defines test cases with expected tool usage
    2. Runs agent with each test case
    3. Extracts and displays tool tracking information
    4. Evaluates performance with DeepEval metrics
    """
    # Define test cases
    test_cases = [
        {
            "name": "web_search_and_file",
            "input": "Find information about machine learning and create a file with results",
            "expected_tools": [
                ToolCall(name="web_search", input_parameters={"query": "machine learning"}),
                ToolCall(name="file_manager", input_parameters={"action": "create", "filename": "results.txt"})
            ],
        },
        {
            "name": "calculator_and_email",
            "input": "Calculate 15 * 8 + 25 and send the result to email test@example.com",
            "expected_tools": [
                ToolCall(name="calculator", input_parameters={"expression": "15 * 8 + 25"}),
                ToolCall(name="email_sender", input_parameters={"recipient": "test@example.com"})
            ],
        },
        {
            "name": "document_and_file",
            "input": "Find documents about Python and delete unnecessary file temp.txt",
            "expected_tools": [
                ToolCall(name="document_retrieval", input_parameters={"topic": "Python"}),
                ToolCall(name="file_manager", input_parameters={"action": "delete", "filename": "temp.txt"})
            ],
        }
    ]

    print_demo_intro(
        "TOOL TRACKING WITH CHECKPOINTER DEMONSTRATION",
        [
            "1. Uses multiple tools to complete tasks",
            "2. Tracks all tool calls in checkpoint",
            "3. Gets evaluated by DeepEval metrics"
        ]
    )

    # Initialize metrics evaluator
    evaluator = DeepEvalMetricsEvaluator(
        tool_correctness_threshold=0.7,
        task_completion_threshold=0.7,
        argument_correctness_threshold=0.7
    )

    for i, test_case in enumerate(test_cases, 1):
        print_scenario_header(i, test_case['name'], test_case['input'])
        print(f"Expected Tools: {[tool.name for tool in test_case['expected_tools']]}")

        # Create graph and checkpointer
        app, checkpointer = create_checkpointed_graph()

        # Create unique thread ID for this conversation
        config = {"configurable": {"thread_id": f"test_case_{i}"}}

        # Initial state
        initial_state = {
            "messages": [HumanMessage(content=test_case['input'])],
            "tool_calls_log": [],
            "execution_history": []
        }

        try:
            # Run agent
            print("\nRunning agent...")
            result = app.invoke(initial_state, config)

            # Extract tool calls from checkpoint
            tool_calls_log, execution_history = extract_tool_calls_from_checkpoint(
                checkpointer,
                config
            )

            # Get final response
            final_message = result['messages'][-1]
            response = final_message.content

            # Display execution summary
            print_execution_summary(response, tool_calls_log, execution_history)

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

            except Exception as e:
                print(f"\n❌ Error evaluating metrics: {e}")
                import traceback
                traceback.print_exc()

        except Exception as e:
            print(f"\n❌ Error during test case execution: {e}")
            import traceback
            traceback.print_exc()

    print_demo_complete()


if __name__ == "__main__":
    # Display available tools
    print("\nAvailable Tools:")
    tools = get_all_tools()
    for tool in tools:
        print(f"  - {tool.name}: {tool.description}")

    print("\n")
    run_tool_tracking_demo()
