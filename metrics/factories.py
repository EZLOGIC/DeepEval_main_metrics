"""
Metric factories for creating DeepEval metrics.

This module provides factory functions for creating metric instances
with proper configuration and dependency injection support.
"""
from typing import Optional
from deepeval.metrics import (
    AnswerRelevancyMetric,
    ContextualPrecisionMetric,
    ContextualRecallMetric,
    ContextualRelevancyMetric,
    FaithfulnessMetric,
)
from models.models import ModelName, Models
from thresholds.thresholds import MetricThresholds, Thresholds


def create_answer_relevancy_metric(
    threshold: Optional[float] = None,
    model: Optional[str] = None,
    include_reason: bool = True
) -> AnswerRelevancyMetric:
    """
    Create an Answer Relevancy metric instance.

    Args:
        threshold: Score threshold (0.0-1.0). If None, uses default from config.
        model: Model name to use. If None, uses default (gpt-4o).
        include_reason: Whether to include reasoning in the result.

    Returns:
        Configured AnswerRelevancyMetric instance.

    Example:
        >>> metric = create_answer_relevancy_metric(threshold=0.8)
        >>> # Use with test case
    """
    if threshold is None:
        threshold = Thresholds.answer_relevancy_threshold
    if model is None:
        model = Models.gpt_4o

    return AnswerRelevancyMetric(
        threshold=threshold,
        model=model,
        include_reason=include_reason
    )


def create_contextual_precision_metric(
    threshold: Optional[float] = None,
    model: Optional[str] = None,
    include_reason: bool = True
) -> ContextualPrecisionMetric:
    """
    Create a Contextual Precision metric instance.

    Args:
        threshold: Score threshold (0.0-1.0). If None, uses default from config.
        model: Model name to use. If None, uses default (gpt-4o).
        include_reason: Whether to include reasoning in the result.

    Returns:
        Configured ContextualPrecisionMetric instance.
    """
    if threshold is None:
        threshold = Thresholds.contextual_precision_threshold
    if model is None:
        model = Models.gpt_4o

    return ContextualPrecisionMetric(
        threshold=threshold,
        model=model,
        include_reason=include_reason
    )


def create_contextual_recall_metric(
    threshold: Optional[float] = None,
    model: Optional[str] = None,
    include_reason: bool = True
) -> ContextualRecallMetric:
    """
    Create a Contextual Recall metric instance.

    Args:
        threshold: Score threshold (0.0-1.0). If None, uses default from config.
        model: Model name to use. If None, uses default (gpt-4o).
        include_reason: Whether to include reasoning in the result.

    Returns:
        Configured ContextualRecallMetric instance.
    """
    if threshold is None:
        threshold = Thresholds.contextual_recall_threshold
    if model is None:
        model = Models.gpt_4o

    return ContextualRecallMetric(
        threshold=threshold,
        model=model,
        include_reason=include_reason
    )


def create_contextual_relevancy_metric(
    threshold: Optional[float] = None,
    model: Optional[str] = None,
    include_reason: bool = True
) -> ContextualRelevancyMetric:
    """
    Create a Contextual Relevancy metric instance.

    Args:
        threshold: Score threshold (0.0-1.0). If None, uses default from config.
        model: Model name to use. If None, uses default (gpt-4o).
        include_reason: Whether to include reasoning in the result.

    Returns:
        Configured ContextualRelevancyMetric instance.
    """
    if threshold is None:
        threshold = Thresholds.contextual_relevancy_threshold
    if model is None:
        model = Models.gpt_4o

    return ContextualRelevancyMetric(
        threshold=threshold,
        model=model,
        include_reason=include_reason
    )


def create_faithfulness_metric(
    threshold: Optional[float] = None,
    model: Optional[str] = None,
    include_reason: bool = True
) -> FaithfulnessMetric:
    """
    Create a Faithfulness metric instance.

    Args:
        threshold: Score threshold (0.0-1.0). If None, uses default from config.
        model: Model name to use. If None, uses default (gpt-4o).
        include_reason: Whether to include reasoning in the result.

    Returns:
        Configured FaithfulnessMetric instance.
    """
    if threshold is None:
        threshold = Thresholds.faithfulness_threshold
    if model is None:
        model = Models.gpt_4o

    return FaithfulnessMetric(
        threshold=threshold,
        model=model,
        include_reason=include_reason
    )


# Convenience function to get default metric instance
def get_default_metric(metric_name: str):
    """
    Get a default configured metric by name.

    Args:
        metric_name: Name of the metric (e.g., 'answer_relevancy')

    Returns:
        Configured metric instance

    Raises:
        ValueError: If metric_name is not recognized

    Example:
        >>> metric = get_default_metric('answer_relevancy')
    """
    factories = {
        'answer_relevancy': create_answer_relevancy_metric,
        'contextual_precision': create_contextual_precision_metric,
        'contextual_recall': create_contextual_recall_metric,
        'contextual_relevancy': create_contextual_relevancy_metric,
        'faithfulness': create_faithfulness_metric,
    }

    factory = factories.get(metric_name)
    if factory is None:
        raise ValueError(
            f"Unknown metric: {metric_name}. "
            f"Available metrics: {', '.join(factories.keys())}"
        )

    return factory()
