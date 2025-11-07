"""
LangSmith tracker for agentic tool usage.

This module provides integration with LangSmith for tracking
and observability of agentic tool calls and execution.
"""

import os
import uuid
import logging
from typing import Dict, Any, Optional
from datetime import datetime

logger = logging.getLogger(__name__)

# Try to import LangSmith
try:
    from langsmith import Client
    LANGSMITH_AVAILABLE = True
except ImportError:
    logger.warning("LangSmith not installed. Install with: pip install langsmith")
    LANGSMITH_AVAILABLE = False
    Client = None


def setup_langsmith_client(project_name: str) -> Optional['Client']:
    """
    Set up LangSmith client with API key from environment.

    Args:
        project_name: Name of the LangSmith project

    Returns:
        LangSmith Client instance or None if setup fails
    """
    if not LANGSMITH_AVAILABLE:
        logger.warning("LangSmith package not available")
        return None

    api_key = os.getenv('LANGSMITH_API_KEY')
    if not api_key:
        logger.warning("LANGSMITH_API_KEY not set in environment")
        return None

    try:
        # Set environment variables for LangSmith
        os.environ['LANGCHAIN_TRACING_V2'] = 'true'
        os.environ['LANGCHAIN_PROJECT'] = project_name

        client = Client(api_key=api_key)
        logger.info(f"✅ LangSmith client configured for project: {project_name}")
        return client

    except Exception as e:
        logger.error(f"❌ Error setting up LangSmith client: {e}")
        return None


def get_langsmith_trace_url(run_id: str, project_name: str) -> str:
    """
    Get LangSmith trace URL for a run.

    Args:
        run_id: Run ID to get trace for
        project_name: Name of the LangSmith project

    Returns:
        Full URL to view trace in LangSmith UI
    """
    base_url = "https://smith.langchain.com"
    # Encode project name for URL
    import urllib.parse
    encoded_project = urllib.parse.quote(project_name)
    return f"{base_url}/o/default/projects/p/{encoded_project}/r/{run_id}"


class LangSmithTracker:
    """
    LangSmith tracker for agentic tool usage.

    Provides methods to:
    - Create and manage runs
    - Log tool executions
    - Track agent execution flow
    - Generate trace URLs
    """

    def __init__(self, client: 'Client', project_name: str):
        """
        Initialize LangSmith tracker.

        Args:
            client: LangSmith Client instance
            project_name: Name of the LangSmith project
        """
        self.client = client
        self.project_name = project_name
        self.session_id = str(uuid.uuid4())
        logger.info(f"LangSmith tracker initialized for project: {project_name}")

    def create_session_run(
        self,
        name: str,
        inputs: Dict[str, Any],
        run_type: str = "chain"
    ) -> str:
        """
        Create a new session run in LangSmith.

        Args:
            name: Name of the run
            inputs: Input data for the run
            run_type: Type of run (chain, llm, tool, etc.)

        Returns:
            Run ID (UUID string)
        """
        try:
            run_id = str(uuid.uuid4())
            self.client.create_run(
                id=run_id,
                name=name,
                run_type=run_type,
                inputs=inputs,
                start_time=datetime.now(),
                session_name=self.session_id,
                project_name=self.project_name
            )
            logger.info(f"✅ LangSmith run created: {run_id} ({name})")
            return run_id

        except Exception as e:
            logger.error(f"❌ Error creating LangSmith run: {e}")
            # Return a dummy ID so execution can continue
            return str(uuid.uuid4())

    def log_tool_execution(
        self,
        parent_run_id: str,
        tool_name: str,
        inputs: Dict[str, Any],
        outputs: Dict[str, Any]
    ) -> str:
        """
        Log a tool execution to LangSmith.

        Args:
            parent_run_id: ID of parent run
            tool_name: Name of the tool
            inputs: Tool input arguments
            outputs: Tool execution results

        Returns:
            Tool run ID (UUID string)
        """
        try:
            tool_run_id = str(uuid.uuid4())
            self.client.create_run(
                id=tool_run_id,
                name=f"tool_{tool_name}",
                run_type="tool",
                inputs=inputs,
                outputs=outputs,
                start_time=datetime.now(),
                end_time=datetime.now(),
                parent_run_id=parent_run_id,
                project_name=self.project_name
            )
            logger.info(f"🔧 Tool execution logged: {tool_name}")
            return tool_run_id

        except Exception as e:
            logger.error(f"❌ Error logging tool execution: {e}")
            return str(uuid.uuid4())

    def log_agent_step(
        self,
        parent_run_id: str,
        step_name: str,
        inputs: Dict[str, Any],
        outputs: Dict[str, Any]
    ) -> str:
        """
        Log an agent execution step to LangSmith.

        Args:
            parent_run_id: ID of parent run
            step_name: Name of the step
            inputs: Step inputs
            outputs: Step outputs

        Returns:
            Step run ID (UUID string)
        """
        try:
            step_run_id = str(uuid.uuid4())
            self.client.create_run(
                id=step_run_id,
                name=step_name,
                run_type="chain",
                inputs=inputs,
                outputs=outputs,
                start_time=datetime.now(),
                end_time=datetime.now(),
                parent_run_id=parent_run_id,
                project_name=self.project_name
            )
            logger.info(f"📝 Agent step logged: {step_name}")
            return step_run_id

        except Exception as e:
            logger.error(f"❌ Error logging agent step: {e}")
            return str(uuid.uuid4())

    def end_session_run(
        self,
        run_id: str,
        outputs: Dict[str, Any],
        error: Optional[str] = None
    ):
        """
        End a session run with final outputs.

        Args:
            run_id: ID of the run to end
            outputs: Final outputs from the run
            error: Optional error message if run failed
        """
        try:
            update_data = {
                "outputs": outputs,
                "end_time": datetime.now()
            }

            if error:
                update_data["error"] = error

            self.client.update_run(run_id=run_id, **update_data)
            logger.info(f"✅ Run completed: {run_id}")

        except Exception as e:
            logger.error(f"❌ Error ending run: {e}")

    def get_trace_url(self, run_id: str) -> str:
        """
        Get LangSmith trace URL for a run.

        Args:
            run_id: Run ID to get trace for

        Returns:
            Full URL to view trace in LangSmith UI
        """
        return get_langsmith_trace_url(run_id, self.project_name)
