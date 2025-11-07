from deepeval.metrics import ImageHelpfulnessMetric
from deepeval.test_case import MLLMTestCase, MLLMImage
from deepeval import assert_test


question = ["Show me how to assemble a bookshelf"]
answer = [
            "Step 1: Lay out all the parts",
            MLLMImage(url="multimodal/images/abstract_art.jpg", local=True),  # Unhelpful
            "Step 2: Attach the side panels",
            MLLMImage(url="multimodal/images/blurry_photo.jpg", local=True),  # Unhelpful
            "Step 3: Insert the shelves",
            MLLMImage(url="multimodal/images/random_objects.jpg", local=True),  # Unhelpful
        ]

answer_1 = [
            "Step 1: Find a safe location and engage parking brake",
            MLLMImage(url="multimodal/images/car_parked.jpg", local=True),  # Helpful
            "Step 2: Loosen the lug nuts with the wrench",
            MLLMImage(url="multimodal/images/abstract_art.jpg", local=True),  # Not helpful
            "Step 3: Jack up the car until the tire is off the ground", 
            MLLMImage(url="multimodal/images/car_jacked.jpg", local=True),  # Helpful
            "Step 4: Remove the flat tire and put on the spare",
            MLLMImage(url="multimodal/images/blurry_photo.jpg", local=True),  # Not helpful
        ]




def test_image_helpfulness_metric():
    test_case = MLLMTestCase(input=question, actual_output=answer)
    metric = ImageHelpfulnessMetric(threshold=0.5)
    assert_test(test_case, [metric])


