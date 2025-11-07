"""
Agent Tools Module.

This module defines all tools available to the agent:
- web_search: Search for information on the internet
- document_retrieval: Retrieve documents by topic
- calculator: Safe mathematical calculations
- email_sender: Send email messages
- file_manager: File operations (create, read, delete)
"""
from langchain_core.tools import tool
from pathlib import Path
from typing import List


@tool
def web_search(query: str) -> str:
    """
    Search for information on the internet.

    Args:
        query: Search query string

    Returns:
        Simulated search results

    Example:
        >>> result = web_search("Python tutorials")
        >>> print(result)
        'Found information for query: Python tutorials'
    """
    return f"Found information for query: {query}"


@tool
def document_retrieval(topic: str) -> str:
    """
    Retrieve documents by topic.

    Args:
        topic: Topic to search documents for

    Returns:
        Simulated document retrieval results

    Example:
        >>> docs = document_retrieval("machine learning")
        >>> print(docs)
        'Found documents for topic: machine learning'
    """
    return f"Found documents for topic: {topic}"


@tool
def calculator(expression: str) -> str:
    """
    Safely calculate mathematical expressions.

    Uses AST-based evaluation to prevent code injection.

    Args:
        expression: Mathematical expression to evaluate

    Returns:
        Calculation result or error message

    Example:
        >>> result = calculator("2 + 2")
        >>> print(result)
        'Result: 4'
    """
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent.parent))
    from utils.safe_calculator import safe_calculate
    return safe_calculate(expression)


@tool
def email_sender(recipient: str, subject: str, message: str) -> str:
    """
    Send email message (simulated).

    Args:
        recipient: Email recipient address
        subject: Email subject
        message: Email body

    Returns:
        Confirmation message

    Example:
        >>> result = email_sender("user@example.com", "Hello", "Test message")
        >>> print(result)
        'Email sent to user@example.com with subject Hello'
    """
    return f"Email sent to {recipient} with subject '{subject}'"


@tool
def file_manager(action: str, filename: str, content: str = "") -> str:
    """
    Manage files (simulated operations).

    Supported actions:
    - create: Create a new file
    - read: Read file contents
    - delete: Delete a file

    Args:
        action: Action to perform (create, read, delete)
        filename: Name of the file
        content: File content (for create action)

    Returns:
        Operation result message

    Example:
        >>> result = file_manager("create", "test.txt", "Hello")
        >>> print(result)
        'File test.txt created with content'
    """
    if action == "create":
        return f"File '{filename}' created with content"
    elif action == "read":
        return f"Contents of file '{filename}': sample content"
    elif action == "delete":
        return f"File '{filename}' deleted"
    else:
        return f"Unknown action: {action}"


def get_all_tools() -> List:
    """
    Get list of all available tools.

    Returns:
        List of tool instances

    Example:
        >>> tools = get_all_tools()
        >>> print([tool.name for tool in tools])
        ['web_search', 'document_retrieval', 'calculator', 'email_sender', 'file_manager']
    """
    return [
        web_search,
        document_retrieval,
        calculator,
        email_sender,
        file_manager
    ]
