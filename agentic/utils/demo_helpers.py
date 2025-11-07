"""
Helper functions for demo scripts.

This module provides common formatting and display functions
for agentic tool tracking demonstration scripts.
"""

from typing import List, Dict, Any


def print_scenario_header(scenario_num: int, scenario_name: str, scenario_input: str):
    """
    Print formatted header for test scenario.

    Args:
        scenario_num: Scenario number
        scenario_name: Name of the scenario
        scenario_input: User input for the scenario
    """
    print(f"\n{'=' * 80}")
    print(f"Test Case {scenario_num}: {scenario_name}")
    print(f"{'=' * 80}")
    print(f"Input: {scenario_input}")


def print_tool_calls_info(tool_calls_log: List[Dict[str, Any]]):
    """
    Print formatted tool calls information.

    Args:
        tool_calls_log: List of tool call dictionaries
    """
    if not tool_calls_log:
        print("\nNo tools called")
        return

    print(f"\n--- Tool Calls ---")
    print(f"Total tools called: {len(tool_calls_log)}")

    for idx, tool_call in enumerate(tool_calls_log, 1):
        print(f"\n  Tool Call {idx}:")
        print(f"    Name: {tool_call['name']}")
        print(f"    Arguments: {tool_call.get('arguments', {})}")
        print(f"    Status: {tool_call.get('status', 'N/A')}")

        # Handle result display
        result = tool_call.get('result', 'N/A')
        if isinstance(result, str):
            # Truncate long results
            result_preview = result[:100] if len(result) > 100 else result
            if len(result) > 100:
                result_preview += "..."
            print(f"    Result: {result_preview}")
        else:
            print(f"    Result: {result}")


def print_demo_intro(demo_name: str, features: List[str]):
    """
    Print formatted demo introduction.

    Args:
        demo_name: Name of the demo
        features: List of features being demonstrated
    """
    print("=" * 80)
    print(demo_name)
    print("=" * 80)
    print(f"\nThis demo shows how the agent:")
    for feature in features:
        print(f"  {feature}")
    print("=" * 80)


def print_demo_complete(with_langsmith: bool = False):
    """
    Print formatted demo completion message.

    Args:
        with_langsmith: Whether LangSmith integration is enabled
    """
    print(f"\n{'=' * 80}")
    print("✅ Demo completed!")
    if with_langsmith:
        print("\n💡 View all traces in LangSmith UI:")
        print("   https://smith.langchain.com")
    print(f"{'=' * 80}")


def print_langsmith_trace_url(trace_url: str):
    """
    Print formatted LangSmith trace URL.

    Args:
        trace_url: LangSmith trace URL
    """
    print(f"\n🔗 LangSmith Trace URL:")
    print(f"   {trace_url}")
    print(f"   (View this URL in browser to see detailed trace with metrics)")


def print_execution_summary(
    response: str,
    tool_calls_log: List[Dict[str, Any]],
    execution_history: List[Dict[str, Any]] = None
):
    """
    Print formatted execution summary.

    Args:
        response: Final agent response
        tool_calls_log: List of tool call dictionaries
        execution_history: Optional execution history
    """
    print(f"\n--- Execution Results ---")

    if execution_history:
        print(f"Total execution steps: {len(execution_history)}")

    print(f"Tools called: {len(tool_calls_log)}")

    # Print tool calls
    print_tool_calls_info(tool_calls_log)

    # Print response
    print(f"\n--- Final Response ---")
    response_preview = response[:200] if len(response) > 200 else response
    if len(response) > 200:
        response_preview += "..."
    print(f"{response_preview}")
