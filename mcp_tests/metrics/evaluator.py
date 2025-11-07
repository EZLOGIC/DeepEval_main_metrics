"""
DeepEval Metrics Evaluator.

This module provides a clean interface for evaluating MCP agent interactions
using DeepEval metrics.
"""

import logging
from typing import List, Dict, Any, Optional
from dataclasses import dataclass

from deepeval.test_case import LLMTestCase, ConversationalTestCase, MCPServer, Turn
from deepeval.test_case.mcp import MCPToolCall
from deepeval.metrics import MCPUseMetric
from deepeval.metrics.mcp.mcp_task_completion import MCPTaskCompletionMetric
from deepeval.metrics.mcp.multi_turn_mcp_use_metric import MultiTurnMCPUseMetric
from mcp.types import TextContent, CallToolResult

logger = logging.getLogger("metrics-evaluator")


@dataclass
class MetricsResult:
    """
    Container for DeepEval metrics evaluation results.

    Attributes:
        task_completion_score: Score for task completion metric
        task_completion_reason: Explanation for task completion score
        multiturn_score: Score for multi-turn MCP use metric
        multiturn_reason: Explanation for multi-turn score
        mcp_use_score: Score for MCP use metric
        mcp_use_reason: Explanation for MCP use score
    """
    task_completion_score: float
    task_completion_reason: Any
    multiturn_score: float
    multiturn_reason: Any
    mcp_use_score: float
    mcp_use_reason: str

    def to_dict(self) -> Dict[str, Any]:
        """Convert metrics result to dictionary format."""
        return {
            "Task Completion": {
                "Score": self.task_completion_score,
                "Reason": self.task_completion_reason
            },
            "Multiturn Mcp Use": {
                "Score": self.multiturn_score,
                "Reason": self.multiturn_reason
            },
            "Mcp Use": {
                "Score": self.mcp_use_score,
                "Reason": self.mcp_use_reason
            }
        }

    def print_summary(self):
        """Print formatted summary of metrics."""
        print(f"   - Task Completion: {self.task_completion_score:.2f}")
        print(f"   - Multi-turn MCP Use: {self.multiturn_score:.2f}")
        print(f"   - MCP Use: {self.mcp_use_score:.2f}")


class DeepEvalMetricsEvaluator:
    """
    Evaluator for DeepEval metrics on MCP agent interactions.

    This class provides a clean interface to evaluate MCP agent performance
    using various DeepEval metrics including task completion, multi-turn use,
    and single-turn MCP use.

    Example:
        >>> evaluator = DeepEvalMetricsEvaluator(
        ...     mcp_server=agent.get_mcp_server_definition(),
        ...     task_completion_threshold=0.7,
        ...     multiturn_threshold=0.5,
        ...     mcp_use_threshold=0.5
        ... )
        >>> result = evaluator.evaluate(
        ...     user_input="Create file test.txt",
        ...     response="File created successfully",
        ...     mcp_interactions=[...]
        ... )
        >>> result.print_summary()
    """

    def __init__(
        self,
        mcp_server: MCPServer,
        task_completion_threshold: float = 0.7,
        multiturn_threshold: float = 0.5,
        mcp_use_threshold: float = 0.5
    ):
        """
        Initialize metrics evaluator.

        Args:
            mcp_server: MCPServer definition with available tools
            task_completion_threshold: Threshold for task completion metric
            multiturn_threshold: Threshold for multi-turn metric
            mcp_use_threshold: Threshold for MCP use metric
        """
        self.mcp_server = mcp_server
        self.task_completion_threshold = task_completion_threshold
        self.multiturn_threshold = multiturn_threshold
        self.mcp_use_threshold = mcp_use_threshold

    def _convert_interactions_to_tool_calls(
        self,
        mcp_interactions: List[Dict[str, Any]]
    ) -> List[MCPToolCall]:
        """
        Convert raw MCP interactions to MCPToolCall objects.

        Args:
            mcp_interactions: List of interaction dictionaries

        Returns:
            List of MCPToolCall objects
        """
        mcp_tool_calls = []

        for interaction in mcp_interactions:
            # Check if interaction is already MCPToolCall
            if isinstance(interaction, MCPToolCall):
                mcp_tool_calls.append(interaction)
                continue

            # Convert dict to MCPToolCall
            # Create CallToolResult with TextContent
            result_text = interaction.get('result_text', '')
            result_content = [TextContent(type="text", text=result_text)]
            result = CallToolResult(content=result_content)

            mcp_call = MCPToolCall(
                name=interaction['name'],
                args=interaction['args'],
                result=result
            )
            mcp_tool_calls.append(mcp_call)

        return mcp_tool_calls

    def _create_turns(
        self,
        user_input: str,
        response: str,
        mcp_tool_calls: List[MCPToolCall]
    ) -> List[Turn]:
        """
        Create conversation turns for multi-turn evaluation.

        Args:
            user_input: Original user input
            response: Final agent response
            mcp_tool_calls: List of MCP tool calls

        Returns:
            List of Turn objects representing the conversation
        """
        if len(mcp_tool_calls) > 1:
            # Multi-turn: separate each tool call into turns
            turns = [Turn(role="user", content=user_input)]

            for idx, mcp_call in enumerate(mcp_tool_calls):
                # Extract result preview
                result_preview = ""
                if mcp_call.result.content:
                    for content_item in mcp_call.result.content:
                        if hasattr(content_item, 'text'):
                            result_preview = content_item.text[:100]
                            break

                assistant_response = (
                    f"Called tool {mcp_call.name} with args: {mcp_call.args}\n"
                    f"Result: {result_preview}"
                )

                turns.append(Turn(
                    role="assistant",
                    content=assistant_response,
                    mcp_tools_called=[mcp_call]
                ))

                # Add continuation turn (except for last tool)
                if idx < len(mcp_tool_calls) - 1:
                    turns.append(Turn(role="user", content="Continue task execution"))

            # Final turn with complete response
            turns.append(Turn(role="assistant", content=response))

        else:
            # Single-turn: one tool call
            turns = [
                Turn(role="user", content=user_input),
                Turn(
                    role="assistant",
                    content=response,
                    mcp_tools_called=mcp_tool_calls
                )
            ]

        return turns

    def evaluate(
        self,
        user_input: str,
        response: str,
        mcp_interactions: List[Dict[str, Any]]
    ) -> MetricsResult:
        """
        Evaluate MCP agent performance using DeepEval metrics.

        Args:
            user_input: Original user input/request
            response: Final agent response
            mcp_interactions: List of MCP tool interactions (dicts or MCPToolCall)

        Returns:
            MetricsResult containing all metric scores and reasons

        Example:
            >>> result = evaluator.evaluate(
            ...     user_input="Create file test.txt with 'Hello'",
            ...     response="File created successfully",
            ...     mcp_interactions=[
            ...         {"name": "file_writer", "args": {...}, "result_text": "..."}
            ...     ]
            ... )
            >>> print(f"Task completion: {result.task_completion_score}")
        """
        try:
            # Convert interactions to MCPToolCall objects
            mcp_tool_calls = self._convert_interactions_to_tool_calls(mcp_interactions)

            # Create turns for conversational test case
            turns = self._create_turns(user_input, response, mcp_tool_calls)

            # Create conversational test case
            convo_test = ConversationalTestCase(
                turns=turns,
                mcp_servers=[self.mcp_server]
            )

            # 1. Task Completion Metric
            task_metric = MCPTaskCompletionMetric(threshold=self.task_completion_threshold)
            task_metric.measure(convo_test)

            # 2. Multi-turn MCP Use Metric
            multiturn_metric = MultiTurnMCPUseMetric(threshold=self.multiturn_threshold)
            multiturn_metric.measure(convo_test)

            # 3. MCP Use Metric (single-turn test case)
            llm_test = LLMTestCase(
                input=user_input,
                actual_output=response,
                mcp_servers=[self.mcp_server],
                mcp_tools_called=mcp_tool_calls
            )
            mcp_use_metric = MCPUseMetric(threshold=self.mcp_use_threshold)
            mcp_use_metric.measure(llm_test)

            # Return results
            return MetricsResult(
                task_completion_score=task_metric.score,
                task_completion_reason=task_metric.reason,
                multiturn_score=multiturn_metric.score,
                multiturn_reason=multiturn_metric.reason,
                mcp_use_score=mcp_use_metric.score,
                mcp_use_reason=mcp_use_metric.reason
            )

        except Exception as e:
            logger.error(f"Error evaluating metrics: {e}")
            import traceback
            traceback.print_exc()

            # Return default scores on error
            return MetricsResult(
                task_completion_score=0.0,
                task_completion_reason=f"Error: {str(e)}",
                multiturn_score=0.0,
                multiturn_reason=f"Error: {str(e)}",
                mcp_use_score=0.0,
                mcp_use_reason=f"Error: {str(e)}"
            )

    def get_mcp_tools_details(
        self,
        mcp_interactions: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """
        Format MCP tool interactions for detailed output.

        Args:
            mcp_interactions: List of MCP tool interactions

        Returns:
            List of formatted tool details
        """
        mcp_tool_calls = self._convert_interactions_to_tool_calls(mcp_interactions)
        mcp_tools_details = []

        for call in mcp_tool_calls:
            result_preview = ""
            if call.result.content:
                result_text = str(call.result.content[0].text) if call.result.content else ""
                result_preview = result_text[:100] + "..." if len(result_text) > 100 else result_text

            mcp_tools_details.append({
                "Tool Name": call.name,
                "Arguments": call.args,
                "Result Preview": result_preview
            })

        return mcp_tools_details
