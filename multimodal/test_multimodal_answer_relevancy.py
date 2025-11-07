from deepeval.metrics import MultimodalAnswerRelevancyMetric
from deepeval.test_case import MLLMTestCase, MLLMImage
from deepeval import assert_test


question = ["Tell me about some landmarks in France"]
answer = [
        "France is home to iconic landmarks like the Eiffel Tower in Paris, the Louvre Museum with its glass pyramid entrance, and the Palace of Versailles with its stunning gardens.",
        MLLMImage(url="https://upload.wikimedia.org/wikipedia/commons/thumb/8/85/Tour_Eiffel_Wikimedia_Commons_%28cropped%29.jpg/640px-Tour_Eiffel_Wikimedia_Commons_%28cropped%29.jpg")
    ]

def test_multimodal_answer_relevancy_metric():
    test_case = MLLMTestCase(input=question, actual_output=answer)
    metric = MultimodalAnswerRelevancyMetric(threshold=0.5)
    assert_test(test_case, [metric])


