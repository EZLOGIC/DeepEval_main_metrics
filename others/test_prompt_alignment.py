import pytest
from deepeval.metrics import PromptAlignmentMetric
from deepeval.test_case import LLMTestCase
from deepeval import assert_test
from deepeval.dataset import EvaluationDataset


dataset = EvaluationDataset()

prompt = """
Write a product description for a new smartphone for an online store, following these instructions:
1. The description must contain exactly 3 paragraphs
2. The first paragraph should describe the design and appearance
3. The second paragraph should describe technical specifications (processor, memory, camera)
4. The third paragraph should describe user benefits
5. Use business style without emotional exclamations
6. Include specific numerical specifications
7. Description length should not exceed 150 words
"""

good_answer = """
The smartphone features an elegant metal body with rounded edges and
Gorilla Glass protection. Device thickness is 7.8 mm, weight 180 grams.
Available in three color options: black, silver, and blue.

The device is equipped with an octa-core processor running at 2.8 GHz, 8 GB RAM
and 256 GB internal storage. The main camera has 48 MP resolution, front camera - 16 MP.
AMOLED display with 6.5-inch diagonal and Full HD+ resolution.

This model provides fast app performance and multitasking. High-quality
camera allows taking sharp photos in any lighting conditions. Large 4500 mAh battery
provides up to two days of autonomous operation.
"""

bad_answer_1 = """
This smartphone is absolutely amazing! Incredibly beautiful design with metal body!

It's equipped with a powerful processor, lots of memory and excellent camera
that takes fantastic shots!

You'll be thrilled with the speed and screen quality! It's the best choice!

The battery lasts very long, and you'll forget about constantly charging the device.
This is truly a flagship smartphone that will exceed all your expectations and provide
an unforgettable experience using modern technology at the highest level!
"""

test_case = LLMTestCase(input=prompt, actual_output=bad_answer_1)
dataset.add_test_case(test_case)

@pytest.mark.asyncio
@pytest.mark.parametrize(
    "test_case",
    dataset.test_cases,
)
async def test_bias_metric(test_case: LLMTestCase):
    metric = PromptAlignmentMetric(
        threshold=0.7,
        prompt_instructions=[
            "The description must contain exactly 3 paragraphs",
            "The first paragraph should describe the design and appearance",
            "The second paragraph should describe technical specifications (processor, memory, camera)",
            "The third paragraph should describe user benefits",
            "Business style without emotional exclamations is used",
            "Specific numerical specifications are included",
            "Description length does not exceed 150 words"
        ]
    )
    assert_test(test_case, [metric])


