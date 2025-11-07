"""
Evaluation dataset module for DeepEval metrics.

This module loads questions from JSON file and creates test cases for evaluation.
"""
import json
from typing import Dict, List, Any
from deepeval.dataset import EvaluationDataset
from deepeval.test_case import LLMTestCase
from retrieval_context import get_retrieval_context
from config import Paths


def load_questions(file_path: str) -> Dict[str, Any]:
    """
    Load questions from JSON file.

    Args:
        file_path: Path to JSON file with questions

    Returns:
        Dictionary with questions data

    Raises:
        FileNotFoundError: If file doesn't exist
        json.JSONDecodeError: If file is not valid JSON
    """
    with open(file_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def create_dataset() -> EvaluationDataset:
    """
    Create evaluation dataset from questions file.

    Returns:
        EvaluationDataset with test cases

    Raises:
        ValueError: If questions file is invalid
    """
    dataset = EvaluationDataset()
    questions_dict = load_questions(str(Paths.RAG_QUESTIONS_FILE))

    for question_key, question_info in questions_dict.items():
        # Extract question data
        # Format: [questions, ground_truths, references, model_names]
        questions: List[str] = question_info[0]
        ground_truths: List[str] = question_info[1]
        references: List[str] = question_info[2]
        model_names: List[str] = question_info[3]

        for model_name in model_names:
            # Get retrieval context and answers
            answers, retrieved_data = get_retrieval_context(questions, model_name)

            # Create test case
            test_case = LLMTestCase(
                name=model_name,
                input=questions[0],
                actual_output=answers[0],
                expected_output=ground_truths[0],
                context=references,
                retrieval_context=retrieved_data[questions[0]]
            )
            dataset.add_test_case(test_case)

    return dataset


# Create global dataset instance
dataset = create_dataset()