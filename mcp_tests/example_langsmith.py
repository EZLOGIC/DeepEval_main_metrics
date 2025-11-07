"""
MCP Agent with LangSmith Integration Example.

This example demonstrates how to:
1. Set up LangSmith tracking
2. Create MCP agent with LangSmith integration
3. Track tool calls in LangSmith
4. View traces in LangSmith UI

Requires:
- LangSmith package: pip install langsmith
- LANGSMITH_API_KEY environment variable
"""

import sys
import os
import asyncio
import logging
from pathlib import Path

# Add parent directory to path to import local mcp module
sys.path.insert(0, str(Path(__file__).parent.parent))

# Configure encoding for Windows
os.environ['PYTHONIOENCODING'] = 'utf-8'
os.environ['TERM'] = 'dumb'

# Import modular MCP components
from mcp_tests.agent import MCPAgent
from mcp_tests.langsmith_tracking import setup_langsmith_client, LangSmithTracker, get_langsmith_trace_url
from mcp_tests.metrics import DeepEvalMetricsEvaluator
from mcp_tests.utils import (
    print_scenario_header,
    print_checkpoint_info,
    print_demo_intro,
    print_demo_complete,
    print_langsmith_trace_url
)

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("mcp-example-langsmith")


async def run_mcp_langsmith_demo():
    """
    Run MCP agent with LangSmith tracking demonstration.

    This function:
    1. Sets up LangSmith client and tracker
    2. Creates MCP agent with LangSmith integration
    3. Runs test scenarios
    4. Logs all interactions to LangSmith
    5. Provides trace URLs for viewing in LangSmith UI
    """
    # Check for LangSmith API key
    if not os.getenv('LANGSMITH_API_KEY'):
        print("WARNING: LANGSMITH_API_KEY not set in environment variables")
        print("   Set it to enable LangSmith tracking:")
        print("   export LANGSMITH_API_KEY='your-api-key'")
        print("\n   Running without LangSmith tracking...\n")
        langsmith_tracker = None
    else:
        # Setup LangSmith client
        print("Setting up LangSmith client...")
        client = setup_langsmith_client("mcp-agent-demo")

        if client:
            langsmith_tracker = LangSmithTracker(client, "mcp-agent-demo")
            print("LangSmith tracking enabled\n")
        else:
            print("WARNING: Failed to setup LangSmith client")
            print("   Running without LangSmith tracking...\n")
            langsmith_tracker = None

    # Path to MCP server
    server_path = Path(__file__).parent / "mcp_server_fixed.py"
    server_command = ["python", str(server_path)]

    # Create agent with LangSmith tracker
    agent = MCPAgent(
        server_command=server_command,
        model_name="gpt-3.5-turbo",
        langsmith_tracker=langsmith_tracker,
        use_improved_prompt=True  # Use improved prompt
    )

    try:
        # Connect to MCP server
        if not await agent.connect():
            print("Failed to connect to MCP server")
            return

        print_demo_intro(
            "MCP AGENT WITH LANGSMITH DEMONSTRATION",
            [
                "1. Uses MCP tools to complete tasks",
                "2. Logs all interactions to LangSmith",
                "3. Provides trace URLs for viewing"
            ]
        )

        # Test scenarios
        test_scenarios = [
            {
                "name": "File Operations with LangSmith",
                "input": "Create file hello.txt with 'Hello from LangSmith!' and read it",
                "run_name": "file_ops_langsmith",
                "thread_id": "langsmith_file_test"
            },
            {
                "name": "Calculator with LangSmith",
                "input": "Calculate (100 * 5 + 250) / 10",
                "run_name": "calc_langsmith",
                "thread_id": "langsmith_calc_test"
            },
            {
                "name": "Complex Task with LangSmith",
                "input": "Calculate 42 * 2, save result to answer.txt, and read the file",
                "run_name": "complex_task_langsmith",
                "thread_id": "langsmith_complex_test"
            }
        ]

        for i, scenario in enumerate(test_scenarios, 1):
            print_scenario_header(i, scenario['name'], scenario['input'])

            # Process request (will be logged to LangSmith)
            print("\nProcessing request...")
            response, state = await agent.process_request(
                user_input=scenario['input'],
                thread_id=scenario['thread_id'],
                run_name=scenario['run_name']
            )

            print(f"\nResponse:\n{response}")

            # Show checkpoint info
            checkpoint_state = agent.get_checkpoint_state(scenario['thread_id'])
            print_checkpoint_info(checkpoint_state)

            # Evaluate with DeepEval metrics
            print(f"\nEvaluating with DeepEval metrics...")
            try:
                # Get MCP interactions
                mcp_interactions = checkpoint_state.get('mcp_interactions', []) if checkpoint_state else []

                # Create metrics evaluator
                evaluator = DeepEvalMetricsEvaluator(
                    mcp_server=agent.get_mcp_server_definition(),
                    task_completion_threshold=0.7,
                    multiturn_threshold=0.5,
                    mcp_use_threshold=0.5
                )

                # Evaluate
                metrics_result = evaluator.evaluate(
                    user_input=scenario['input'],
                    response=response,
                    mcp_interactions=mcp_interactions
                )

                # Print metrics summary
                metrics_result.print_summary()

                # Update LangSmith run with metrics
                if langsmith_tracker and agent.current_run_id:
                    # Get formatted tool details
                    mcp_tools_details = evaluator.get_mcp_tools_details(mcp_interactions)

                    # Get tool names
                    mcp_tool_calls = evaluator._convert_interactions_to_tool_calls(mcp_interactions)

                    langsmith_tracker.end_session_run(
                        run_id=agent.current_run_id,
                        outputs={
                            "Final Response": response,
                            "Mcp Tools Used": [call.name for call in mcp_tool_calls],
                            "Mcp Tools Details": mcp_tools_details,
                            "Total Mcp Calls": len(mcp_tool_calls),
                            "Metrics": metrics_result.to_dict()
                        }
                    )

            except Exception as e:
                logger.error(f"Error evaluating metrics: {e}")
                import traceback
                traceback.print_exc()

                # Close run even if metrics evaluation failed
                if langsmith_tracker and agent.current_run_id:
                    langsmith_tracker.end_session_run(
                        run_id=agent.current_run_id,
                        outputs={
                            "Final Response": response,
                            "error": str(e)
                        }
                    )

            # Show LangSmith trace URL
            if langsmith_tracker and agent.current_run_id:
                trace_url = get_langsmith_trace_url(
                    agent.current_run_id,
                    "mcp-agent-demo"
                )
                print_langsmith_trace_url(trace_url)

        print_demo_complete(with_langsmith=bool(langsmith_tracker))

    except Exception as e:
        logger.error(f"Error during demo: {e}")
        import traceback
        traceback.print_exc()

    finally:
        await agent.disconnect()


async def run_comparison_demo():
    """
    Run comparison between basic and improved prompts.

    This demo shows the difference between:
    - Basic system prompt
    - Improved system prompt with detailed task breakdown
    """
    print("\n" + "=" * 80)
    print("PROMPT COMPARISON DEMO")
    print("=" * 80)
    print("\nComparing basic vs improved system prompts\n")

    server_path = Path(__file__).parent / "mcp_server_fixed.py"
    server_command = ["python", str(server_path)]

    test_input = "Create file test.txt with 'Hello' and read it"

    # Test 1: Basic prompt
    print("\n--- Test 1: Basic Prompt ---")
    agent_basic = MCPAgent(
        server_command=server_command,
        use_improved_prompt=False  # Basic prompt
    )

    try:
        await agent_basic.connect()
        response, state = await agent_basic.process_request(
            test_input,
            thread_id="basic_prompt_test"
        )
        print(f"Response: {response}")
        print(f"Tools used: {len(state.get('mcp_interactions', []))}")

    finally:
        await agent_basic.disconnect()

    # Test 2: Improved prompt
    print("\n--- Test 2: Improved Prompt ---")
    agent_improved = MCPAgent(
        server_command=server_command,
        use_improved_prompt=True  # Improved prompt
    )

    try:
        await agent_improved.connect()
        response, state = await agent_improved.process_request(
            test_input,
            thread_id="improved_prompt_test"
        )
        print(f"Response: {response}")
        print(f"Tools used: {len(state.get('mcp_interactions', []))}")

    finally:
        await agent_improved.disconnect()

    print("\n" + "=" * 80)
    print("Comparison completed!")
    print("=" * 80)


if __name__ == "__main__":
    print("Starting MCP Agent with LangSmith Demo...\n")

    # Run main demo
    asyncio.run(run_mcp_langsmith_demo())

    # Optionally run comparison demo
    # Uncomment to test prompt comparison:
    # print("\n")
    # asyncio.run(run_comparison_demo())
