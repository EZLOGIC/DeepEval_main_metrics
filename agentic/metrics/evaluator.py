"""
DeepEval metrics evaluator for agentic tool tracking.

This module provides evaluation of agentic tool usage with DeepEval metrics:
- ToolCorrectnessMetric: Evaluates if correct tools were used
- TaskCompletionMetric: Evaluates if task was completed successfully
- ArgumentCorrectnessMetric: Evaluates if tool arguments were correct
"""

from typing import List, Dict, Any
from dataclasses import dataclass
import logging

from deepeval.test_case import ToolCall, LLMTestCase
from deepeval.metrics import (
    ToolCorrectnessMetric,
    TaskCompletionMetric,
    ArgumentCorrectnessMetric
)

logger = logging.getLogger(__name__)


@dataclass
class MetricsResult:
    """
    Container for DeepEval metrics results.

    Attributes:
        tool_correctness_score: Score from ToolCorrectnessMetric (0-1)
        tool_correctness_reason: Explanation for tool correctness score
        task_completion_score: Score from TaskCompletionMetric (0-1)
        task_completion_reason: Explanation for task completion score
        argument_correctness_score: Score from ArgumentCorrectnessMetric (0-1)
        argument_correctness_reason: Explanation for argument correctness score
    """
    tool_correctness_score: float
    tool_correctness_reason: str
    task_completion_score: float
    task_completion_reason: str
    argument_correctness_score: float
    argument_correctness_reason: str

    def print_summary(self):
        """Print formatted summary of metrics results."""
        print(f"\n--- DeepEval Metrics ---")
        print(f"🎯 Tool Correctness: {self.tool_correctness_score:.2f}")
        print(f"   Reason: {self.tool_correctness_reason}")
        print(f"✅ Task Completion: {self.task_completion_score:.2f}")
        print(f"   Reason: {self.task_completion_reason}")
        print(f"📝 Argument Correctness: {self.argument_correctness_score:.2f}")
        print(f"   Reason: {self.argument_correctness_reason}")

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary format."""
        return {
            "tool_correctness": {
                "score": self.tool_correctness_score,
                "reason": self.tool_correctness_reason
            },
            "task_completion": {
                "score": self.task_completion_score,
                "reason": self.task_completion_reason
            },
            "argument_correctness": {
                "score": self.argument_correctness_score,
                "reason": self.argument_correctness_reason
            }
        }


class DeepEvalMetricsEvaluator:
    """
    Evaluator for agentic tool usage with DeepEval metrics.

    This class provides a simple interface to evaluate tool usage
    with multiple DeepEval metrics at once.
    """

    def __init__(
        self,
        tool_correctness_threshold: float = 0.7,
        task_completion_threshold: float = 0.7,
        argument_correctness_threshold: float = 0.7
    ):
        """
        Initialize evaluator with metric thresholds.

        Args:
            tool_correctness_threshold: Threshold for tool correctness metric
            task_completion_threshold: Threshold for task completion metric
            argument_correctness_threshold: Threshold for argument correctness metric
        """
        self.tool_correctness = ToolCorrectnessMetric(threshold=tool_correctness_threshold)
        self.task_completion = TaskCompletionMetric(threshold=task_completion_threshold)
        self.argument_correctness = ArgumentCorrectnessMetric(threshold=argument_correctness_threshold)

    def evaluate(
        self,
        user_input: str,
        actual_output: str,
        tool_calls_log: List[Dict[str, Any]],
        expected_tools: List[ToolCall]
    ) -> MetricsResult:
        """
        Evaluate tool usage with all metrics.

        Args:
            user_input: Original user input/request
            actual_output: Final agent response
            tool_calls_log: List of tool call dictionaries from checkpoint
            expected_tools: List of expected ToolCall objects

        Returns:
            MetricsResult containing all metric scores and reasons
        """
        # Convert tool calls log to DeepEval ToolCall format
        actual_tool_calls = self._convert_tool_calls(tool_calls_log)

        # Create LLM test case
        test_case = LLMTestCase(
            input=user_input,
            actual_output=actual_output,
            tools_called=actual_tool_calls,
            expected_tools=expected_tools
        )

        # Evaluate with each metric
        try:
            self.tool_correctness.measure(test_case)
            tool_correctness_score = self.tool_correctness.score
            tool_correctness_reason = self.tool_correctness.reason
        except Exception as e:
            logger.error(f"Error evaluating tool correctness: {e}")
            tool_correctness_score = 0.0
            tool_correctness_reason = f"Error: {str(e)}"

        try:
            self.task_completion.measure(test_case)
            task_completion_score = self.task_completion.score
            task_completion_reason = self.task_completion.reason
        except Exception as e:
            logger.error(f"Error evaluating task completion: {e}")
            task_completion_score = 0.0
            task_completion_reason = f"Error: {str(e)}"

        try:
            self.argument_correctness.measure(test_case)
            argument_correctness_score = self.argument_correctness.score
            argument_correctness_reason = self.argument_correctness.reason
        except Exception as e:
            logger.error(f"Error evaluating argument correctness: {e}")
            argument_correctness_score = 0.0
            argument_correctness_reason = f"Error: {str(e)}"

        return MetricsResult(
            tool_correctness_score=tool_correctness_score,
            tool_correctness_reason=tool_correctness_reason,
            task_completion_score=task_completion_score,
            task_completion_reason=task_completion_reason,
            argument_correctness_score=argument_correctness_score,
            argument_correctness_reason=argument_correctness_reason
        )

    def _convert_tool_calls(self, tool_calls_log: List[Dict[str, Any]]) -> List[ToolCall]:
        """
        Convert tool calls log to DeepEval ToolCall format.

        Args:
            tool_calls_log: List of tool call dictionaries

        Returns:
            List of DeepEval ToolCall objects
        """
        return [
            ToolCall(
                name=tc['name'],
                arguments=tc.get('arguments', {}),
                input_parameters=tc.get('arguments', {}),  # Required for ArgumentCorrectnessMetric
                output=tc.get('result', '')
            )
            for tc in tool_calls_log
        ]

    def get_tool_details(self, tool_calls_log: List[Dict[str, Any]]) -> str:
        """
        Get formatted string with tool call details.

        Args:
            tool_calls_log: List of tool call dictionaries

        Returns:
            Formatted string with tool call information
        """
        if not tool_calls_log:
            return "No tools called"

        details = []
        for idx, tc in enumerate(tool_calls_log, 1):
            detail = f"{idx}. {tc['name']}("
            args = tc.get('arguments', {})
            if args:
                arg_strs = [f"{k}={v}" for k, v in args.items()]
                detail += ", ".join(arg_strs)
            detail += ")"
            details.append(detail)

        return "\n".join(details)
