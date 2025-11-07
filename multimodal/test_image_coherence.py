from deepeval.metrics import ImageCoherenceMetric
from deepeval.test_case import MLLMTestCase, MLLMImage
from deepeval import assert_test


question = ["Show how to make pancakes with step-by-step photos"]
answer = [
            "Step 1: Mix flour, eggs and milk in a bowl",
            MLLMImage(url="multimodal/images/mixing_batter.jpg", local=True),
            "Step 2: Heat the pan and add oil", 
            MLLMImage(url="multimodal/images/heating_pan.jpg", local=True),
            "Step 3: Pour batter on pan and cook until golden",
            MLLMImage(url="multimodal/images/cooking_pancake.jpg", local=True),
            "Step 4: Flip the pancake and cook other side",
            MLLMImage(url="multimodal/images/flipping_pancake.jpg", local=True),
            "Done! Serve hot with jam or honey"
        ]




def test_image_coherence_metric():
    test_case = MLLMTestCase(input=question, actual_output=answer)
    metric = ImageCoherenceMetric(threshold=0.5)
    assert_test(test_case, [metric])


