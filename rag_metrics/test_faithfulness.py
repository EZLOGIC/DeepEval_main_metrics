"""
Test Faithfulness metric on RAG evaluation dataset.

This test evaluates whether the generated answer is faithful to the given
context - checks if the answer contains hallucinations or unsupported claims.
"""
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
from deepeval.test_case import LLMTestCase
from metrics.faithfulness import metric
from eval_dataset import dataset
from deepeval import assert_test


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "test_case",
    dataset.test_cases,
)
async def test_faithfulness(test_case: LLMTestCase):
    """
    Test faithfulness for each test case in the dataset.

    Args:
        test_case: LLMTestCase with input, output, and context
    """
    assert_test(test_case, [metric])