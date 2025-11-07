"""
LangSmith Tracker for MCP Agent.

This module provides tracking and logging capabilities for LangSmith integration.
"""

import os
import uuid
import logging
from typing import Dict, Optional
from datetime import datetime

logger = logging.getLogger("mcp-langsmith-tracker")

# Check if LangSmith is available
try:
    from langsmith import Client
    LANGSMITH_AVAILABLE = True
except ImportError:
    logger.warning("LangSmith not installed. Install: pip install langsmith")
    LANGSMITH_AVAILABLE = False
    Client = None


class LangSmithTracker:
    """
    Tracker for recording MCP agent data in LangSmith.

    This class provides methods to:
    - Create session runs
    - Log MCP tool calls
    - Track execution flow
    - Generate trace URLs

    Example:
        >>> client = setup_langsmith_client("my-project")
        >>> tracker = LangSmithTracker(client, "my-project")
        >>>
        >>> # Create session run
        >>> run_id = tracker.create_session_run(
        ...     name="mcp_agent_request",
        ...     inputs={"user_input": "Create file test.txt"}
        ... )
        >>>
        >>> # Log tool call
        >>> tracker.log_mcp_tool_call(
        ...     parent_run_id=run_id,
        ...     tool_name="file_writer",
        ...     inputs={"path": "test.txt", "content": "Hello"},
        ...     outputs={"result": "File created"}
        ... )
        >>>
        >>> # End session
        >>> tracker.end_session_run(run_id, outputs={"response": "Done"})
    """

    def __init__(self, client, project_name: str):
        """
        Initialize LangSmith tracker.

        Args:
            client: LangSmith Client instance
            project_name: Name of the LangSmith project
        """
        self.client = client
        self.project_name = project_name
        self.session_id = str(uuid.uuid4())

    def create_session_run(self, name: str, inputs: dict) -> str:
        """
        Create main run for a session.

        Args:
            name: Name of the run (e.g., "mcp_agent_request")
            inputs: Input data for the run

        Returns:
            Run ID string

        Example:
            >>> run_id = tracker.create_session_run(
            ...     name="file_operations",
            ...     inputs={"task": "Create and read file"}
            ... )
        """
        try:
            run_id = str(uuid.uuid4())
            self.client.create_run(
                id=run_id,
                name=name,
                run_type="chain",
                inputs=inputs,
                start_time=datetime.now(),
                session_name=self.session_id,
                project_name=self.project_name
            )
            logger.info(f"LangSmith run created: {run_id}")
            return run_id

        except Exception as e:
            logger.error(f"Error creating LangSmith run: {e}")
            return str(uuid.uuid4())

    def log_mcp_tool_call(
        self,
        parent_run_id: str,
        tool_name: str,
        inputs: dict,
        outputs: dict
    ) -> str:
        """
        Log MCP tool call in LangSmith.

        Args:
            parent_run_id: ID of parent run
            tool_name: Name of MCP tool
            inputs: Tool input arguments
            outputs: Tool execution results

        Returns:
            Tool run ID string

        Example:
            >>> tool_run_id = tracker.log_mcp_tool_call(
            ...     parent_run_id=run_id,
            ...     tool_name="calculator",
            ...     inputs={"expression": "2+2"},
            ...     outputs={"result": "4"}
            ... )
        """
        try:
            tool_run_id = str(uuid.uuid4())
            self.client.create_run(
                id=tool_run_id,
                name=f"mcp_tool_{tool_name}",
                run_type="tool",
                inputs=inputs,
                outputs=outputs,
                start_time=datetime.now(),
                end_time=datetime.now(),
                parent_run_id=parent_run_id,
                project_name=self.project_name
            )
            logger.info(f"MCP tool call logged: {tool_name}")
            return tool_run_id

        except Exception as e:
            logger.error(f"Error logging MCP tool call: {e}")
            return str(uuid.uuid4())

    def end_session_run(self, run_id: str, outputs: dict):
        """
        Close run with final outputs.

        Args:
            run_id: ID of run to close
            outputs: Final output data

        Example:
            >>> tracker.end_session_run(
            ...     run_id=run_id,
            ...     outputs={"final_response": "Task completed"}
            ... )
        """
        try:
            self.client.update_run(
                run_id=run_id,
                outputs=outputs,
                end_time=datetime.now()
            )
            logger.info(f"LangSmith run completed: {run_id}")

        except Exception as e:
            logger.error(f"Error ending LangSmith run: {e}")


def setup_langsmith_client(project_name: str = "mcp-agent-demo") -> Optional[Client]:
    """
    Set up LangSmith client.

    Requires LANGSMITH_API_KEY environment variable.

    Args:
        project_name: Name of LangSmith project

    Returns:
        LangSmith Client instance or None if setup fails

    Example:
        >>> import os
        >>> os.environ['LANGSMITH_API_KEY'] = 'your-api-key'
        >>> client = setup_langsmith_client("my-mcp-project")
        >>> if client:
        ...     tracker = LangSmithTracker(client, "my-mcp-project")
    """
    if not LANGSMITH_AVAILABLE:
        logger.warning("LangSmith not available")
        return None

    langsmith_api_key = os.getenv('LANGSMITH_API_KEY')
    if not langsmith_api_key:
        logger.warning("LANGSMITH_API_KEY not set")
        return None

    try:
        client = Client(api_key=langsmith_api_key)
        logger.info(f"LangSmith client configured for project: {project_name}")
        return client

    except Exception as e:
        logger.error(f"Error setting up LangSmith client: {e}")
        return None


def get_langsmith_trace_url(run_id: str, project_name: str = "default") -> str:
    """
    Get URL for trace in LangSmith UI.

    Args:
        run_id: Run ID
        project_name: Project name

    Returns:
        URL string for LangSmith trace

    Example:
        >>> run_id = "abc-123-def"
        >>> url = get_langsmith_trace_url(run_id, "my-project")
        >>> print(f"View trace: {url}")
    """
    base_url = "https://smith.langchain.com"
    return f"{base_url}/o/default/projects/p/{project_name}/r/{run_id}"
