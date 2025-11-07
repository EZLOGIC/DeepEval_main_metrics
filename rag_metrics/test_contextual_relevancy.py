"""
Test Contextual Relevancy metric on RAG evaluation dataset.

This test evaluates the relevancy of retrieved context - whether the retrieved
context contains only relevant information for answering the question.
"""
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
from deepeval.test_case import LLMTestCase
from metrics.contextual_relevancy import metric
from eval_dataset import dataset
from deepeval import assert_test


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "test_case",
    dataset.test_cases,
)
async def test_contextual_relevancy(test_case: LLMTestCase):
    """
    Test contextual relevancy for each test case in the dataset.

    Args:
        test_case: LLMTestCase with input, output, and retrieval context
    """
    assert_test(test_case, [metric])