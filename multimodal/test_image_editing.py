from deepeval.metrics import ImageEditingMetric
from deepeval.test_case import MLLMTestCase, MLLMImage
from deepeval import assert_test


question = ["Change the color of the shoes to blue.",
            MLLMImage(url="multimodal/images/red_shoes.jpg", local=True)]
answer = [MLLMImage(url="multimodal/images/blue_shoes.jpg", local=True)]


def test_image_editing_metric():
    test_case = MLLMTestCase(input=question, actual_output=answer)
    metric = ImageEditingMetric(threshold=0.5)
    assert_test(test_case, [metric])


