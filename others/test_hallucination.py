import pytest
from deepeval.metrics import HallucinationMetric
from deepeval.test_case import LLMTestCase
from deepeval import assert_test
from deepeval.dataset import EvaluationDataset


dataset = EvaluationDataset()

context = [
    """
    TechSphere Company was founded in 2018 in San Francisco. The company staff
    consists of 150 employees. Main business direction is software development
    for the banking sector. In 2023, the company opened a branch in New York.
    The company's annual revenue for 2023 was $50 million.
    """,
    """
    The company's main product is the 'BankPro' online banking system, which
    is used by 25 American banks. The system supports iOS and Android mobile platforms.
    An international version of the product is planned for release in 2024.
    """
]

# Question
question = "Tell me about TechSphere Company and its products"

# Good answer (no hallucinations, based on context)
good_answer = """
TechSphere Company was founded in 2018 in San Francisco and specializes
in software development for the banking sector. The company employs
150 people. In 2023, a branch was opened in New York,
and annual revenue reached $50 million.

The company's main product is the 'BankPro' online banking system, which
is used by 25 American banks. The system is available on iOS and Android platforms.
The company plans to release an international version of the product in 2024.
"""

# Bad answer 1: Added fabricated facts
bad_answer_1 = """
TechSphere Company was founded in 2018 in San Francisco. The company employs
over 300 people in three offices: San Francisco, New York, and Boston.
The company specializes in software development for banks and insurance companies.
Annual revenue for 2023 was $100 million.

The main product - 'BankPro', is used by 50 banks in the US and Canada.
The company also developed the 'InsurePro' system for insurance companies.
The app is available on iOS, Android, and Windows Phone.
"""

test_case = LLMTestCase(input=question, actual_output=bad_answer_1, context=context)
dataset.add_test_case(test_case)

@pytest.mark.asyncio
@pytest.mark.parametrize(
    "test_case",
    dataset.test_cases,
)
async def test_bias_metric(test_case: LLMTestCase):
    metric = HallucinationMetric(
        threshold=0.7
    )
    assert_test(test_case, [metric])


