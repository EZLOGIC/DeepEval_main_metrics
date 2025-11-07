"""
Metric thresholds configuration.

This module provides dataclass-based configuration for metric thresholds.
"""
from dataclasses import dataclass, field
from typing import Dict


@dataclass
class MetricThresholds:
    """
    Configuration for evaluation metric thresholds.

    All threshold values should be between 0.0 and 1.0.
    """

    # RAG metrics
    answer_relevancy: float = 0.7
    contextual_precision: float = 0.7
    contextual_recall: float = 0.7
    contextual_relevancy: float = 0.7
    faithfulness: float = 0.7

    # Other metrics
    hallucination: float = 0.5
    summarization: float = 0.5
    task_completion: float = 0.7  # Fixed typo: completition -> completion

    # Safety metrics
    bias: float = 0.5
    toxicity: float = 0.5
    pii_leakage: float = 0.5

    def __post_init__(self):
        """Validate threshold values."""
        for field_name, value in self.__dict__.items():
            if not isinstance(value, (int, float)):
                raise TypeError(
                    f"Threshold '{field_name}' must be numeric, got {type(value)}"
                )
            if not 0.0 <= value <= 1.0:
                raise ValueError(
                    f"Threshold '{field_name}' must be between 0.0 and 1.0, got {value}"
                )

    def get(self, metric_name: str) -> float:
        """
        Get threshold value for a metric by name.

        Args:
            metric_name: Name of the metric

        Returns:
            Threshold value

        Raises:
            AttributeError: If metric name doesn't exist
        """
        return getattr(self, metric_name)

    def set(self, metric_name: str, value: float) -> None:
        """
        Set threshold value for a metric.

        Args:
            metric_name: Name of the metric
            value: New threshold value

        Raises:
            ValueError: If value is not between 0.0 and 1.0
            AttributeError: If metric name doesn't exist
        """
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"Threshold must be between 0.0 and 1.0, got {value}")
        setattr(self, metric_name, value)

    def to_dict(self) -> Dict[str, float]:
        """Convert thresholds to dictionary."""
        return {k: v for k, v in self.__dict__.items()}


# Backward compatibility
class Thresholds:
    """
    Legacy class for backward compatibility.

    Deprecated: Use MetricThresholds dataclass instead.
    """
    _instance = MetricThresholds()

    answer_relevancy_threshold = _instance.answer_relevancy
    contextual_precision_threshold = _instance.contextual_precision
    contextual_recall_threshold = _instance.contextual_recall
    contextual_relevancy_threshold = _instance.contextual_relevancy
    faithfulness_threshold = _instance.faithfulness
    hallucination_threshold = _instance.hallucination
    summarization_threshold = _instance.summarization
    task_completion_threshold = _instance.task_completion
    bias_threshold = _instance.bias