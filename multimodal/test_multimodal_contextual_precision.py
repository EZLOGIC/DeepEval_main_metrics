from deepeval.metrics import MultimodalContextualPrecisionMetric
from deepeval.test_case import MLLMTestCase, MLLMImage
from deepeval import assert_test



question=["Tell me about some landmarks in France"]
answer=[
    "France is home to iconic landmarks like the Eiffel Tower in Paris.",
    MLLMImage(url="https://upload.wikimedia.org/wikipedia/commons/thumb/8/85/Tour_Eiffel_Wikimedia_Commons_%28cropped%29.jpg/640px-Tour_Eiffel_Wikimedia_Commons_%28cropped%29.jpg")
]
expected_output=[
    "The Eiffel Tower is located in Paris, France.",
    MLLMImage(url="https://upload.wikimedia.org/wikipedia/commons/thumb/8/85/Tour_Eiffel_Wikimedia_Commons_%28cropped%29.jpg/640px-Tour_Eiffel_Wikimedia_Commons_%28cropped%29.jpg")
]
retrieval_context=[
    MLLMImage(url="https://upload.wikimedia.org/wikipedia/commons/thumb/8/85/Tour_Eiffel_Wikimedia_Commons_%28cropped%29.jpg/640px-Tour_Eiffel_Wikimedia_Commons_%28cropped%29.jpg"),
    "The Eiffel Tower is a wrought-iron lattice tower built in the late 19th century.",
    MLLMImage(url="https://upload.wikimedia.org/wikipedia/commons/thumb/e/e6/Paris_Night.jpg/640px-Paris_Night.jpg")
]


def test_multimodal_contextual_precision_metric():
    test_case = MLLMTestCase(input=question, actual_output=answer, expected_output=expected_output, retrieval_context=retrieval_context)
    metric = MultimodalContextualPrecisionMetric(threshold=0.5)
    assert_test(test_case, [metric])


