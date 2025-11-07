"""
Faithfulness Metric Configuration.

This metric evaluates whether the generated answer is faithful to the given
context - checks if the answer contains hallucinations or unsupported claims.

Usage Example:
    from metrics.faithfulness import metric
    from deepeval import assert_test

    # Use with default configuration
    assert_test(test_case, [metric])
"""
from deepeval.metrics import FaithfulnessMetric
from models.models import Models
from thresholds.thresholds import Thresholds


# Create Faithfulness metric with explicit configuration
metric = FaithfulnessMetric(
    # Threshold: minimum score (0.0-1.0) required to pass the test
    threshold=Thresholds.faithfulness_threshold,  # Default: 0.7

    # Model: LLM model used to evaluate faithfulness
    model=Models.gpt_4o,  # Using GPT-4o for evaluation

    # Include reason: whether to include explanation of the score
    include_reason=True  # Provides reasoning for the score
)