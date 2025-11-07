"""
Contextual Precision Metric Configuration.

This metric evaluates the precision of retrieved context - measures how many
of the retrieved contexts are relevant to answering the question.

Usage Example:
    from metrics.contextual_precision import metric
    from deepeval import assert_test

    # Use with default configuration
    assert_test(test_case, [metric])
"""
from deepeval.metrics import ContextualPrecisionMetric
from models.models import Models
from thresholds.thresholds import Thresholds


# Create Contextual Precision metric with explicit configuration
metric = ContextualPrecisionMetric(
    # Threshold: minimum score (0.0-1.0) required to pass the test
    threshold=Thresholds.contextual_precision_threshold,  # Default: 0.7

    # Model: LLM model used to evaluate contextual precision
    model=Models.gpt_4o,  # Using GPT-4o for evaluation

    # Include reason: whether to include explanation of the score
    include_reason=True  # Provides reasoning for the score
)