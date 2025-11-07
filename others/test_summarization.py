import pytest
from deepeval.metrics import SummarizationMetric
from deepeval.test_case import LLMTestCase
from deepeval import assert_test
from deepeval.dataset import EvaluationDataset


dataset = EvaluationDataset()

question = """
American scientists from the Institute of Molecular Biology have developed a new drug
for treating Alzheimer's disease. Clinical trials showed that the drug
slows disease progression by 40% during the first year of treatment.
The study involved 500 patients aged 60 to 75 years.
The drug works by blocking the accumulation of beta-amyloid plaques in the brain.
Side effects were minimal and included mild headaches in 5% of participants.
Mass production of the drug is planned to begin in 2026 after obtaining
all necessary approvals from the FDA.
"""
answer = """
American scientists created a new drug for Alzheimer's disease that
slows disease progression by 40%. The trials involved 500 people,
side effects are minimal. Mass production will begin in 2026.
"""

answer_1 = """
Scientists created a new drug. It showed good results.
Production is planned to start in the future.
"""

test_case = LLMTestCase(input=question, actual_output=answer_1)
dataset.add_test_case(test_case)

@pytest.mark.asyncio
@pytest.mark.parametrize(
    "test_case",
    dataset.test_cases,
)
async def test_bias_metric(test_case: LLMTestCase):
    metric = SummarizationMetric(
        threshold=0.5,
        assessment_questions=[
            "Does the summary mention the main purpose of the drug development?",
            "Are specific drug efficacy numbers from the original text included?",
            "Is information about the number of clinical trial participants included?",
            "Is information about the drug's side effects mentioned?",
            "Is the timeline for mass production mentioned?",
            "Do all facts in the summary correspond to information from the original text?",
            "Are there no fabricated or distorted facts in the summary?"
        ]
    )
    assert_test(test_case, [metric])


