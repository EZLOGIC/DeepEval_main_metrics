import pytest
from deepeval.metrics import JsonCorrectnessMetric
from deepeval.test_case import LLMTestCase
from deepeval import assert_test
from deepeval.dataset import EvaluationDataset
from pydantic import BaseModel
from typing import List


dataset = EvaluationDataset()

class Specifications(BaseModel):
    weight: float
    color: str
    material: str

class ProductSchema(BaseModel):
    name: str
    category: str
    price: float
    in_stock: bool
    specifications: Specifications
    tags: List[str]

json_schema = ProductSchema

# Prompt
prompt = """
Create a product description for 'Ceramic Mug' in JSON format with the following fields:
- name (string)
- category (string)
- price (number)
- in_stock (boolean)
- specifications (object with fields: weight (number), color (string), material (string))
- tags (array of strings)
"""

# Good answer (matches schema)
good_answer = """{
    "name": "Ceramic Mug",
    "category": "Kitchenware",
    "price": 450,
    "in_stock": true,
    "specifications": {
        "weight": 0.3,
        "color": "white",
        "material": "ceramic"
    },
    "tags": ["mug", "kitchenware", "ceramic", "gift"]
}"""

# Bad answer 1: Incorrect data types
bad_answer_1 = """{
    "name": "Ceramic Mug",
    "category": "Kitchenware",
    "price": "450 dollars",
    "in_stock": "yes",
    "specifications": {
        "weight": "300 grams",
        "color": "white",
        "material": "ceramic"
    },
    "tags": ["mug", "kitchenware", "ceramic", "gift"]
}"""

test_case = LLMTestCase(input=prompt, actual_output=bad_answer_1)
dataset.add_test_case(test_case)

@pytest.mark.asyncio
@pytest.mark.parametrize(
    "test_case",
    dataset.test_cases,
)
async def test_bias_metric(test_case: LLMTestCase):
    metric = JsonCorrectnessMetric(
        threshold=0.7,
        expected_schema=json_schema,
    )
    assert_test(test_case, [metric])


