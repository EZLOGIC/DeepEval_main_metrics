"""
Retrieval context module for getting answers and contexts from RAG chain.

This module provides functionality to get LLM responses with retrieved context.
Uses modern LCEL (LangChain Expression Language) approach for compatibility
with LangChain 1.0+.
"""
from typing import List, Dict, Tuple
from langchain_community.chat_models import ChatDeepInfra
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from retriever import retriever
from config import LLMSettings


def format_docs(docs):
    """Format retrieved documents for the prompt."""
    return "\n\n".join(doc.page_content for doc in docs)


def get_retrieval_context(
    question: List[str],
    model_name: str
) -> Tuple[List[str], Dict[str, List[str]]]:
    """
    Get answers and retrieval contexts for a list of questions using RAG.

    Uses modern LCEL (LangChain Expression Language) approach for compatibility
    with LangChain 1.0+.

    Args:
        question: List of questions to process
        model_name: Name of the LLM model to use

    Returns:
        Tuple containing:
        - List of answer strings
        - Dictionary mapping questions to their retrieved contexts

    Raises:
        ValueError: If question list is empty
    """
    if not question:
        raise ValueError("Question list cannot be empty")

    answers: List[str] = []
    contexts: List[List[str]] = []

    # Initialize LLM with configured settings
    llm = ChatDeepInfra(
        model=model_name,
        temperature=LLMSettings.DEFAULT_TEMPERATURE,
        max_tokens=LLMSettings.DEFAULT_MAX_TOKENS
    )

    # Create prompt template for RAG
    template = """Answer the question based only on the following context:

{context}

Question: {question}

Answer:"""

    prompt = ChatPromptTemplate.from_template(template)

    # Create RAG chain using LCEL
    rag_chain = (
        {
            "context": lambda x: format_docs(retriever.invoke(x["question"])),
            "question": lambda x: x["question"]
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    for query in question:
        # Get retrieved documents
        retrieved_docs = retriever.invoke(query)

        # Get model response using the chain
        answer = rag_chain.invoke({"question": query})
        answers.append(answer)

        # Extract relevant context
        retrieved_contexts = [doc.page_content for doc in retrieved_docs]
        contexts.append(retrieved_contexts)

    # Print retrieved contexts for verification
    for i, context in enumerate(contexts):
        print(f"\nContext for query '{question[i]}':")
        for doc in context:
            print(doc)

    # Save in structured format
    retrieved_data = {
        question[i]: contexts[i] for i in range(len(question))
    }

    return answers, retrieved_data