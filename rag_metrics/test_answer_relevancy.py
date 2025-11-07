"""
Test Answer Relevancy metric on RAG evaluation dataset.

This test evaluates how relevant the generated answers are to the input questions.
"""
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
from deepeval.test_case import LLMTestCase
from metrics.answer_relevancy import metric
from eval_dataset import dataset
from deepeval import assert_test


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "test_case",
    dataset.test_cases,
)
async def test_answer_relevancy(test_case: LLMTestCase):
    """
    Test answer relevancy for each test case in the dataset.

    Args:
        test_case: LLMTestCase with input, output, and context
    """
    assert_test(test_case, [metric])