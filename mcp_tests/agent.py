"""
MCP Agent Main Class.

This module contains the main MCPAgent class that integrates all components:
- MCP server connection
- LangGraph workflow
- Tool execution
- LangSmith tracking (optional)
- State checkpointing
"""

import logging
from typing import List, Optional, Dict, Any, Tuple
from pathlib import Path

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, BaseMessage
from langgraph.checkpoint.memory import MemorySaver

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.types import Tool, CallToolResult, TextContent

from deepeval.test_case import MCPServer

from mcp_tests.state import MCPAgentState
from mcp_tests.graph import create_agent_node, build_mcp_graph, extract_from_checkpoint
from mcp_tests.langsmith_tracking import LangSmithTracker

logger = logging.getLogger("mcp-agent")


class MCPAgent:
    """
    MCP Agent with LangGraph and optional LangSmith integration.

    This class provides a complete MCP agent that can:
    - Connect to MCP servers
    - Execute MCP tools
    - Track conversation state with checkpointer
    - Log to LangSmith (optional)
    - Evaluate with DeepEval metrics

    Example:
        >>> # Basic usage
        >>> agent = MCPAgent(
        ...     server_command=["python", "mcp_server.py"],
        ...     model_name="gpt-3.5-turbo"
        ... )
        >>> await agent.connect()
        >>>
        >>> # Process request
        >>> response, state = await agent.process_request(
        ...     "Create file test.txt with 'Hello'",
        ...     thread_id="conversation_1"
        ... )
        >>>
        >>> # Get checkpoint state
        >>> saved_state = agent.get_checkpoint_state("conversation_1")

        >>> # With LangSmith
        >>> agent = MCPAgent(
        ...     server_command=["python", "mcp_server.py"],
        ...     langsmith_tracker=tracker,
        ...     use_improved_prompt=True
        ... )
    """

    def __init__(
        self,
        server_command: List[str],
        model_name: str = "gpt-3.5-turbo",
        langsmith_tracker: Optional[LangSmithTracker] = None,
        use_improved_prompt: bool = False
    ):
        """
        Initialize MCP Agent.

        Args:
            server_command: Command to start MCP server (e.g., ["python", "server.py"])
            model_name: OpenAI model name (default: "gpt-3.5-turbo")
            langsmith_tracker: Optional LangSmithTracker for logging
            use_improved_prompt: Whether to use improved system prompt
        """
        self.server_command = server_command
        self.model_name = model_name
        self.llm = ChatOpenAI(temperature=0, model=model_name)
        self.langsmith_tracker = langsmith_tracker
        self.use_improved_prompt = use_improved_prompt

        # MCP connection
        self.session: Optional[ClientSession] = None
        self.transport_context = None
        self.available_tools: List[Tool] = []

        # LangGraph components
        self.checkpointer: Optional[MemorySaver] = None
        self.graph = None

        # Tracking
        self.current_run_id: Optional[str] = None

    async def connect(self) -> bool:
        """
        Connect to MCP server and initialize graph.

        Returns:
            True if connection successful, False otherwise

        Example:
            >>> agent = MCPAgent(["python", "server.py"])
            >>> if await agent.connect():
            ...     print("Connected successfully")
        """
        try:
            logger.info(f"Connecting to MCP server: {' '.join(self.server_command)}")

            # Create server parameters
            server_params = StdioServerParameters(
                command=self.server_command[0],
                args=self.server_command[1:] if len(self.server_command) > 1 else []
            )

            # Create transport context
            self.transport_context = stdio_client(server_params)
            read_stream, write_stream = await self.transport_context.__aenter__()

            # Create and initialize session
            self.session = ClientSession(read_stream, write_stream)
            await self.session.__aenter__()
            await self.session.initialize()

            # Get available tools
            tools_result = await self.session.list_tools()
            self.available_tools = tools_result.tools

            logger.info(f"Connection established. Available tools: {len(self.available_tools)}")
            for tool in self.available_tools:
                logger.info(f"  - {tool.name}: {tool.description}")

            # Build graph
            self._build_graph()

            return True

        except Exception as e:
            logger.error(f"Error connecting to MCP server: {e}")
            import traceback
            traceback.print_exc()
            return False

    async def disconnect(self):
        """
        Disconnect from MCP server.

        Example:
            >>> await agent.disconnect()
        """
        try:
            if self.session:
                await self.session.__aexit__(None, None, None)
            if self.transport_context:
                await self.transport_context.__aexit__(None, None, None)
            logger.info("Disconnected from MCP server")

        except Exception as e:
            logger.error(f"Error during disconnect: {e}")

    async def call_mcp_tool(
        self,
        tool_name: str,
        arguments: Dict[str, Any]
    ) -> Tuple[CallToolResult, str]:
        """
        Call MCP tool with logging.

        Args:
            tool_name: Name of tool to call
            arguments: Tool arguments

        Returns:
            Tuple of (CallToolResult, result_text)

        Example:
            >>> result, text = await agent.call_mcp_tool(
            ...     "file_writer",
            ...     {"path": "test.txt", "content": "Hello"}
            ... )
        """
        if not self.session:
            raise RuntimeError("MCP server not connected")

        try:
            logger.info(f"Calling tool {tool_name} with arguments: {arguments}")

            # Call tool
            result = await self.session.call_tool(tool_name, arguments)

            # Extract text content
            result_text = ""
            if result.content:
                for content in result.content:
                    if isinstance(content, TextContent):
                        result_text += content.text + "\n"

            # Log to LangSmith if available
            if self.langsmith_tracker and self.current_run_id:
                self.langsmith_tracker.log_mcp_tool_call(
                    parent_run_id=self.current_run_id,
                    tool_name=tool_name,
                    inputs=arguments,
                    outputs={"result": result_text}
                )

            logger.info(f"Tool {tool_name} executed successfully")
            return result, result_text

        except Exception as e:
            logger.error(f"Error calling tool {tool_name}: {e}")
            raise

    def _build_graph(self):
        """Build LangGraph workflow with checkpointer."""
        # Create agent node
        agent_node = create_agent_node(
            llm=self.llm,
            available_tools=self.available_tools,
            call_mcp_tool_func=self.call_mcp_tool,
            use_improved_prompt=self.use_improved_prompt
        )

        # Build graph with checkpointer
        self.graph, self.checkpointer = build_mcp_graph(
            agent_node=agent_node,
            with_checkpointer=True
        )

        logger.info("LangGraph workflow built successfully")

    async def process_request(
        self,
        user_input: str,
        thread_id: str = "default",
        run_name: Optional[str] = None
    ) -> Tuple[str, MCPAgentState]:
        """
        Process user request with state checkpointing.

        Args:
            user_input: User's input message
            thread_id: Thread ID for checkpointer
            run_name: Optional name for LangSmith run

        Returns:
            Tuple of (final_response, final_state)

        Example:
            >>> response, state = await agent.process_request(
            ...     "Calculate 2+2 and save to file",
            ...     thread_id="calc_task",
            ...     run_name="calculation_request"
            ... )
            >>> print(response)
            >>> print(f"Tools used: {len(state['mcp_interactions'])}")
        """
        # Create LangSmith run if tracker available
        if self.langsmith_tracker:
            self.current_run_id = self.langsmith_tracker.create_session_run(
                name=run_name or "mcp_agent_request",
                inputs={"user_input": user_input}
            )

        # Configuration for checkpointer
        config = {"configurable": {"thread_id": thread_id}}

        # Initial state
        initial_state: MCPAgentState = {
            "messages": [HumanMessage(content=user_input)],
            "mcp_interactions": [],
            "execution_history": [],
            "current_task": user_input
        }

        try:
            # Execute graph
            result = await self.graph.ainvoke(initial_state, config=config)

            # Get final response
            final_message = result["messages"][-1]
            final_response = (
                final_message.content
                if hasattr(final_message, 'content')
                else str(final_message)
            )

            # Note: LangSmith run is NOT closed here - it should be closed by the caller
            # after metrics are computed (if needed). This allows the caller to add
            # metrics and other data to the run before closing it.

            return final_response, result

        except Exception as e:
            logger.error(f"Error processing request: {e}")
            import traceback
            traceback.print_exc()
            return f"Error: {str(e)}", initial_state

    def get_checkpoint_state(self, thread_id: str = "default") -> Optional[MCPAgentState]:
        """
        Get saved state from checkpoint.

        Args:
            thread_id: Thread ID to retrieve

        Returns:
            MCPAgentState or None if not found

        Example:
            >>> state = agent.get_checkpoint_state("conversation_1")
            >>> if state:
            ...     print(f"Messages: {len(state['messages'])}")
            ...     print(f"Tools used: {len(state['mcp_interactions'])}")
        """
        if not self.checkpointer:
            return None

        config = {"configurable": {"thread_id": thread_id}}
        checkpoint_data = self.checkpointer.get(config)

        if checkpoint_data and "channel_values" in checkpoint_data:
            return checkpoint_data["channel_values"]

        return None

    def get_mcp_server_definition(self) -> MCPServer:
        """
        Create MCPServer object for DeepEval metrics.

        Returns:
            MCPServer instance

        Example:
            >>> mcp_server = agent.get_mcp_server_definition()
            >>> test_case = LLMTestCase(
            ...     input="test",
            ...     actual_output="result",
            ...     mcp_servers=[mcp_server]
            ... )
        """
        return MCPServer(
            server_name="mcp-tools-server",
            available_tools=self.available_tools
        )
