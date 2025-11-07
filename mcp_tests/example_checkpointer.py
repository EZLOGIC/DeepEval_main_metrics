"""
MCP Agent with Checkpointer Example.

This example demonstrates how to:
1. Create an MCP agent with state checkpointing
2. Process requests with tool tracking
3. Evaluate with DeepEval metrics
4. Extract and display checkpoint data

The agent uses checkpointer to save conversation state
and track all MCP tool interactions.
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

from mcp_tests.agent import MCPAgent
from mcp_tests.metrics import DeepEvalMetricsEvaluator
from mcp_tests.utils import (
    print_scenario_header,
    print_checkpoint_info,
    print_demo_intro,
    print_demo_complete
)

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("mcp-example-checkpointer")


async def run_mcp_checkpointer_demo():
    """
    Run MCP agent checkpointer demonstration.

    This function:
    1. Creates MCP agent with checkpointer
    2. Runs test scenarios
    3. Tracks tool usage
    4. Evaluates with DeepEval metrics
    """
    # Path to MCP server
    server_path = Path(__file__).parent / "mcp_server_fixed.py"
    server_command = ["python", str(server_path)]

    # Create agent
    agent = MCPAgent(
        server_command=server_command,
        model_name="gpt-3.5-turbo",
        use_improved_prompt=True  # Use improved prompt for better task breakdown
    )

    try:
        # Connect to MCP server
        if not await agent.connect():
            print("Failed to connect to MCP server")
            return

        print_demo_intro(
            "MCP AGENT WITH CHECKPOINTER DEMONSTRATION",
            [
                "1. Uses MCP tools to complete tasks",
                "2. Tracks all tool calls in checkpoint",
                "3. Gets evaluated by DeepEval metrics"
            ]
        )

        # Test scenarios
        test_scenarios = [
            {
                "name": "File Operations",
                "input": "Create file test.txt with content 'Hello MCP!' and read it",
                "description": "Test file creation and reading",
                "thread_id": "file_ops_test"
            },
            {
                "name": "Calculator and File",
                "input": "Calculate (25 * 4 + 10) / 3 and save result to calc_result.txt",
                "description": "Test calculator and file operations",
                "thread_id": "calc_file_test"
            },
            {
                "name": "Multi-step Task",
                "input": "Create file numbers.txt with '1,2,3', read it, and calculate sum of those numbers",
                "description": "Test multi-step complex task",
                "thread_id": "multi_step_test"
            }
        ]

        for i, scenario in enumerate(test_scenarios, 1):
            print_scenario_header(i, scenario['name'], scenario['input'])
            print(f"Description: {scenario['description']}")

            # Process request
            print("\nProcessing request...")
            response, state = await agent.process_request(
                scenario['input'],
                thread_id=scenario['thread_id']
            )

            print(f"\nResponse:\n{response}")

            # Get checkpoint state
            checkpoint_state = agent.get_checkpoint_state(scenario['thread_id'])
            print_checkpoint_info(checkpoint_state)

            # Evaluate with DeepEval metrics
            print(f"\nDeepEval Metrics Evaluation:")
            print("-" * 50)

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
                mcp_interactions=state.get('mcp_interactions', [])
            )

            # Print results
            print(f"Task Completion Score: {metrics_result.task_completion_score:.2f}")
            print(f"   Reason: {metrics_result.task_completion_reason}")
            print(f"Multi-turn Score: {metrics_result.multiturn_score:.2f}")
            print(f"   Reason: {metrics_result.multiturn_reason}")
            print(f"MCP Use Score: {metrics_result.mcp_use_score:.2f}")
            print(f"   Reason: {metrics_result.mcp_use_reason}")

        print_demo_complete()

    except Exception as e:
        logger.error(f"Error during demo: {e}")
        import traceback
        traceback.print_exc()

    finally:
        await agent.disconnect()


if __name__ == "__main__":
    print("Starting MCP Agent with Checkpointer Demo...\n")
    asyncio.run(run_mcp_checkpointer_demo())
