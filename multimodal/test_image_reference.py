from deepeval.metrics import ImageReferenceMetric
from deepeval.test_case import MLLMTestCase, MLLMImage
from deepeval import assert_test


question = ["Describe some famous architectural landmarks"]
answer = [
             "The Eiffel Tower in Paris is a wrought-iron lattice tower built in 1889, standing 330 meters tall with distinctive architectural ironwork.",
            MLLMImage(url="multimodal/images/eiffel_tower.jpg", local=True),
            "The Sydney Opera House features distinctive white shell-shaped roof structures that appear to float above the harbor.",
            MLLMImage(url="multimodal/images/opera_house.jpg", local=True),
            "Big Ben is London's famous clock tower with Gothic Revival architecture, featuring a large clock face and pointed spire.",
            MLLMImage(url="multimodal/images/big_ben.jpg", local=True)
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




def test_image_reference_metric():
    test_case = MLLMTestCase(input=question, actual_output=answer)
    metric = ImageReferenceMetric(threshold=0.5)
    assert_test(test_case, [metric])


