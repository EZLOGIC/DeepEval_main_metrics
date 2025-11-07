"""
Project configuration for DeepEval Metrics.

All paths, constants, and settings are stored here for easy management.
Configure via .env file - see .env.example for all available options.
"""
import os
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Project root directory
PROJECT_ROOT = Path(__file__).parent.absolute()


class Paths:
    """
    Project file and directory paths.

    All paths can be configured via .env file.
    See .env.example for configuration options.
    """

    # Root directory
    ROOT = PROJECT_ROOT

    # Data files
    RAG_QUESTIONS_FILE = ROOT / os.getenv(
        'RAG_QUESTIONS_FILE',
        'rag_questions.json'
    )

    # Vector store path
    # This should point to your FAISS vector store directory
    # Set via VECTOR_STORE_PATH in .env file
    VECTOR_STORE_PATH = Path(os.getenv(
        'VECTOR_STORE_PATH',
        str(ROOT / 'data' / 'vector_store')  # Default: ./data/vector_store
    ))

    # MCP server path (optional, only for MCP examples)
    # Set via MCP_SERVER_PATH in .env file if using MCP examples
    MCP_SERVER_PATH = Path(os.getenv(
        'MCP_SERVER_PATH',
        str(ROOT / 'mcp_tests' / 'mcp_server_fixed.py')  # Default: use included server
    ))

    # Logs directory
    LOGS_DIR = ROOT / 'logs'
    LOGS_DIR.mkdir(exist_ok=True)


class LLMSettings:
    """
    Settings for LLM models.

    Configure via .env file:
    - DEFAULT_TEMPERATURE: Controls randomness (0.0 = deterministic, 1.0 = creative)
    - DEFAULT_MAX_TOKENS: Maximum length of generated responses
    """

    DEFAULT_TEMPERATURE: float = float(os.getenv('DEFAULT_TEMPERATURE', '0'))
    DEFAULT_MAX_TOKENS: int = int(os.getenv('DEFAULT_MAX_TOKENS', '1000'))


class RetrieverSettings:
    """
    Settings for document retriever.

    Configure via .env file:
    - RETRIEVER_TOP_K: Number of documents to retrieve
    - RETRIEVER_SEARCH_TYPE: Search algorithm (similarity, mmr, similarity_score_threshold)
    """

    TOP_K: int = int(os.getenv('RETRIEVER_TOP_K', '2'))
    SEARCH_TYPE: str = os.getenv('RETRIEVER_SEARCH_TYPE', 'similarity')


class APIKeys:
    """
    API keys for external services.

    Required:
    - OPENAI_API_KEY: For embeddings and GPT models

    Optional:
    - DEEPINFRA_API_KEY: For alternative LLM models
    - LANGSMITH_API_KEY: For tracing and observability
    """

    OPENAI_API_KEY: Optional[str] = os.getenv('OPENAI_API_KEY')
    DEEPINFRA_API_KEY: Optional[str] = os.getenv('DEEPINFRA_API_KEY')
    LANGSMITH_API_KEY: Optional[str] = os.getenv('LANGSMITH_API_KEY')


# Экспорт для удобного импорта
__all__ = [
    'Paths',
    'LLMSettings',
    'RetrieverSettings',
    'APIKeys',
    'PROJECT_ROOT'
]
