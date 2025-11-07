"""
Contextual Relevancy Metric Configuration.

This metric evaluates the relevancy of retrieved context - measures if the
retrieved context contains only relevant information for answering the question.

Usage Example:
    from metrics.contextual_relevancy import metric
    from deepeval import assert_test

    # Use with default configuration
    assert_test(test_case, [metric])
"""
from deepeval.metrics import ContextualRelevancyMetric
from models.models import Models
from thresholds.thresholds import Thresholds


# Create Contextual Relevancy metric with explicit configuration
metric = ContextualRelevancyMetric(
    # Threshold: minimum score (0.0-1.0) required to pass the test
    threshold=Thresholds.contextual_relevancy_threshold,  # Default: 0.7

    # Model: LLM model used to evaluate contextual relevancy
    model=Models.gpt_4o,  # Using GPT-4o for evaluation

    # Include reason: whether to include explanation of the score
    include_reason=True  # Provides reasoning for the score
)