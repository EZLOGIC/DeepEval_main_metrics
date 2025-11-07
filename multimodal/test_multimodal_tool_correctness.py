from deepeval.metrics import MultimodalToolCorrectnessMetric
from deepeval.test_case import MLLMTestCase, ToolCall
from deepeval import assert_test

# Тестовые данные
question = ["What's in this image?"]
answer = ["The image shows a pair of running shoes."]

tools_called = [ToolCall(name="ImageAnalysis")]
expected_tools = [ToolCall(name="ImageAnalysis")]


def test_multimodal_tool_correctness_metric():

    test_case = MLLMTestCase(
        input=question,
        actual_output=answer,
        tools_called=tools_called,
        expected_tools=expected_tools
    )
    # Используем высокий threshold, чтобы тест упал
    metric = MultimodalToolCorrectnessMetric(threshold=0.9)
    assert_test(test_case, [metric])
