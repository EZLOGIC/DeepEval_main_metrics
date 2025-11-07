"""
Test Contextual Recall metric on RAG evaluation dataset.

This test evaluates the recall of retrieved context - whether all relevant
information needed to answer the question is present in the context.
"""
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
from deepeval.test_case import LLMTestCase
from metrics.contextual_recall import metric
from eval_dataset import dataset
from deepeval import assert_test


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "test_case",
    dataset.test_cases,
)
async def test_contextual_recall(test_case: LLMTestCase):
    """
    Test contextual recall for each test case in the dataset.

    Args:
        test_case: LLMTestCase with input, output, expected output, and context
    """
    assert_test(test_case, [metric])