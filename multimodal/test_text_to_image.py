from deepeval.metrics import TextToImageMetric
from deepeval.test_case import MLLMTestCase, MLLMImage
from deepeval import assert_test


question = ["Generate a minimalist watercolor painting of a single cherry blossom branch"]
answer = [MLLMImage(url="multimodal/images/watercolor_cherry_blossom.jpg", local=True)]


def test_text_to_image_metric():
    test_case = MLLMTestCase(input=question, actual_output=answer)
    metric = TextToImageMetric(threshold=0.5)
    assert_test(test_case, [metric])


