"""
Helper functions for demo scripts.

This module provides common formatting and display functions
for MCP agent demonstration scripts.
"""

from typing import Dict, Any, List, Optional


def print_scenario_header(scenario_num: int, scenario_name: str, scenario_input: str):
    """
    Print formatted header for test scenario.

    Args:
        scenario_num: Scenario number
        scenario_name: Name of the scenario
        scenario_input: User input for the scenario
    """
    print(f"\n{'=' * 80}")
    print(f"Test {scenario_num}: {scenario_name}")
    print(f"{'=' * 80}")
    print(f"Input: {scenario_input}")


def print_checkpoint_info(checkpoint_state: Dict[str, Any]):
    """
    Print formatted checkpoint state information.

    Args:
        checkpoint_state: Checkpoint state dictionary
    """
    if not checkpoint_state:
        return

    print(f"\nCheckpoint saved:")
    print(f"   - Messages: {len(checkpoint_state.get('messages', []))}")
    print(f"   - MCP interactions: {len(checkpoint_state.get('mcp_interactions', []))}")
    print(f"   - Execution steps: {len(checkpoint_state.get('execution_history', []))}")

    # Show MCP tool details
    mcp_interactions = checkpoint_state.get('mcp_interactions', [])
    if mcp_interactions:
        print(f"\nMCP Tool Calls:")
        for idx, interaction in enumerate(mcp_interactions, 1):
            print(f"   {idx}. {interaction['name']}")
            print(f"      Args: {interaction['args']}")
            # Handle encoding issues in result_text
            try:
                result_text = interaction.get('result_text', '')
                result_preview = result_text[:100] if result_text else ''
                if result_preview:
                    print(f"      Result: {result_preview}...")
            except (UnicodeEncodeError, KeyError):
                print(f"      Result: [Result contains non-ASCII characters or unavailable]")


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
    print("Demo completed!")
    if with_langsmith:
        print("\nCheck LangSmith UI to view all traces:")
        print("   https://smith.langchain.com")
    print(f"{'=' * 80}")


def print_langsmith_trace_url(trace_url: str):
    """
    Print formatted LangSmith trace URL.

    Args:
        trace_url: LangSmith trace URL
    """
    print(f"\nLangSmith Trace URL:")
    print(f"   {trace_url}")
    print(f"   (View this URL in browser to see detailed trace with metrics)")
