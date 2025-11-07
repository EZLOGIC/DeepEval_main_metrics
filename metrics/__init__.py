"""
Metrics package for DeepEval evaluation metrics.

This package contains configurations for various DeepEval metrics:
- Answer Relevancy: Evaluates relevance of answer to question
- Contextual Precision: Measures precision of retrieved context
- Contextual Recall: Measures recall of retrieved context
- Contextual Relevancy: Evaluates relevancy of retrieved context
- Faithfulness: Checks if answer is faithful to context

Usage:
    from metrics.answer_relevancy import metric
    from deepeval import assert_test

    assert_test(test_case, [metric])
"""

# Import all metric instances for convenience
from .answer_relevancy import metric as answer_relevancy_metric
from .contextual_precision import metric as contextual_precision_metric
from .contextual_recall import metric as contextual_recall_metric
from .contextual_relevancy import metric as contextual_relevancy_metric
from .faithfulness import metric as faithfulness_metric

__all__ = [
    'answer_relevancy_metric',
    'contextual_precision_metric',
    'contextual_recall_metric',
    'contextual_relevancy_metric',
    'faithfulness_metric',
]
