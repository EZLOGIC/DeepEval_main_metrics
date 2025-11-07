"""
Contextual Recall Metric Configuration.

This metric evaluates the recall of retrieved context - measures if all
relevant information needed to answer the question is present in the context.

Usage Example:
    from metrics.contextual_recall import metric
    from deepeval import assert_test

    # Use with default configuration
    assert_test(test_case, [metric])
"""
from deepeval.metrics import ContextualRecallMetric
from models.models import Models
from thresholds.thresholds import Thresholds


# Create Contextual Recall metric with explicit configuration
metric = ContextualRecallMetric(
    # Threshold: minimum score (0.0-1.0) required to pass the test
    threshold=Thresholds.contextual_recall_threshold,  # Default: 0.7

    # Model: LLM model used to evaluate contextual recall
    model=Models.gpt_4o,  # Using GPT-4o for evaluation

    # Include reason: whether to include explanation of the score
    include_reason=True  # Provides reasoning for the score
)