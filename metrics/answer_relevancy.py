"""
Answer Relevancy Metric Configuration.

This metric evaluates how relevant the generated answer is to the input question.

Usage Example:
    from metrics.answer_relevancy import metric
    from deepeval import assert_test

    # Use with default configuration
    assert_test(test_case, [metric])

    # Or create custom metric
    custom_metric = AnswerRelevancyMetric(
        threshold=0.8,  # Custom threshold
        model="gpt-4o",
        include_reason=True
    )
"""
from deepeval.metrics import AnswerRelevancyMetric
from models.models import Models
from thresholds.thresholds import Thresholds


# Create Answer Relevancy metric with explicit configuration
metric = AnswerRelevancyMetric(
    # Threshold: minimum score (0.0-1.0) required to pass the test
    threshold=Thresholds.answer_relevancy_threshold,  # Default: 0.7

    # Model: LLM model used to evaluate answer relevancy
    model=Models.gpt_4o,  # Using GPT-4o for evaluation

    # Include reason: whether to include explanation of the score
    include_reason=True  # Provides reasoning for the score
)