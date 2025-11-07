# -*- coding: utf-8 -*-
"""
FIXED MCP Server - returns List[ContentBlock] instead of CallToolResult
Solution for GitHub Issue #987
"""
import sys
import os
import io
import json
import math
import asyncio
import logging
from typing import Any, Dict, List
from pathlib import Path

# Setup encoding for Windows
if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

# MCP imports
from mcp.server import Server
from mcp.server.models import InitializationOptions
from mcp.server.stdio import stdio_server
from mcp.types import TextContent, Tool
import mcp.types as types

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger("mcp-tools-server-fixed")

# Simple class for notification options
class NotificationOptions:
    def __init__(self):
        self.tools_changed = False
        self.prompts_changed = False
        self.resources_changed = False

# Initialize server
app = Server("mcp-tools-server-fixed")

# Working directory for file operations
WORK_DIR = Path(__file__).parent / "mcp_workspace"
WORK_DIR.mkdir(exist_ok=True)

@app.list_tools()
async def list_tools() -> List[Tool]:
    """Returns list of available tools"""
    return [
        Tool(
            name="file_reader",
            description="Reads file content from working directory",
            inputSchema={
                "type": "object",
                "properties": {
                    "file_path": {
                        "type": "string",
                        "description": "Path to file relative to working directory"
                    }
                },
                "required": ["file_path"]
            }
        ),
        Tool(
            name="file_writer",
            description="Writes or creates file in working directory",
            inputSchema={
                "type": "object",
                "properties": {
                    "file_path": {
                        "type": "string",
                        "description": "Path to file relative to working directory"
                    },
                    "content": {
                        "type": "string",
                        "description": "Content to write to file"
                    },
                    "mode": {
                        "type": "string",
                        "description": "Write mode: 'write' (overwrite) or 'append' (add to end)",
                        "enum": ["write", "append"],
                        "default": "write"
                    }
                },
                "required": ["file_path", "content"]
            }
        ),
        Tool(
            name="directory_list",
            description="Gets list of files and folders in directory",
            inputSchema={
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Path to directory (default '.')",
                        "default": "."
                    },
                    "recursive": {
                        "type": "boolean",
                        "description": "Recursive subdirectory traversal",
                        "default": False
                    }
                }
            }
        ),
        Tool(
            name="calculator",
            description="Performs mathematical calculations",
            inputSchema={
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "Mathematical expression to evaluate"
                    },
                    "precision": {
                        "type": "integer",
                        "description": "Number of decimal places",
                        "default": 2
                    }
                },
                "required": ["expression"]
            }
        ),
    ]

@app.call_tool()
async def call_tool(name: str, arguments: Any) -> List[types.TextContent]:
    """Handle tool calls - returns List[ContentBlock]"""
    try:
        logger.info(f"🔧 Tool called: {name} with args: {arguments}")

        if name == "file_reader":
            return await _handle_file_reader(arguments)
        elif name == "file_writer":
            return await _handle_file_writer(arguments)
        elif name == "directory_list":
            return await _handle_directory_list(arguments)
        elif name == "calculator":
            return await _handle_calculator(arguments)
        else:
            return [TextContent(type="text", text=f"Unknown tool: {name}")]

    except Exception as e:
        logger.error(f"❌ Error in tool {name}: {e}")
        return [TextContent(type="text", text=f"Error: {str(e)}")]

async def _handle_file_reader(args: Dict[str, Any]) -> List[types.TextContent]:
    """File reading handler"""
    file_path = args.get("file_path")
    if not file_path:
        return [TextContent(type="text", text="File path not specified")]

    full_path = WORK_DIR / file_path

    try:
        if not full_path.exists():
            return [TextContent(type="text", text=f"File not found: {file_path}")]

        with open(full_path, 'r', encoding='utf-8') as f:
            content = f.read()

        result = f"File content {file_path}:\n\n{content}"
        logger.info(f"✅ Successfully read file: {file_path}")

        return [TextContent(type="text", text=result)]

    except Exception as e:
        logger.error(f"❌ Error reading file {file_path}: {e}")
        return [TextContent(type="text", text=f"Error reading file: {str(e)}")]

async def _handle_file_writer(args: Dict[str, Any]) -> List[types.TextContent]:
    """File writing handler"""
    file_path = args.get("file_path")
    content = args.get("content")
    mode = args.get("mode", "write")

    if not file_path or content is None:
        return [TextContent(type="text", text="File path or content not specified")]

    full_path = WORK_DIR / file_path

    try:
        full_path.parent.mkdir(parents=True, exist_ok=True)

        write_mode = 'a' if mode == 'append' else 'w'
        with open(full_path, write_mode, encoding='utf-8') as f:
            f.write(content)

        action = "appended to" if mode == 'append' else "written to"
        result = f"Content {action} file {file_path}"
        logger.info(f"✅ Successfully wrote to file: {file_path}")

        return [TextContent(type="text", text=result)]

    except Exception as e:
        logger.error(f"❌ Error writing file {file_path}: {e}")
        return [TextContent(type="text", text=f"Error writing file: {str(e)}")]

async def _handle_directory_list(args: Dict[str, Any]) -> List[types.TextContent]:
    """Directory listing handler"""
    path = args.get("path", ".")
    recursive = args.get("recursive", False)

    full_path = WORK_DIR / path if path != "." else WORK_DIR

    try:
        if not full_path.exists():
            return [TextContent(type="text", text=f"Directory not found: {path}")]

        items = []
        if recursive:
            for item in full_path.rglob("*"):
                rel_path = item.relative_to(WORK_DIR)
                items.append(f"{'[DIR]' if item.is_dir() else '[FILE]'} {rel_path}")
        else:
            for item in full_path.iterdir():
                rel_path = item.relative_to(WORK_DIR) if path == "." else item.name
                items.append(f"{'[DIR]' if item.is_dir() else '[FILE]'} {rel_path}")

        result = f"Directory content {path}:\n\n"
        result += "\n".join(items) if items else "Directory is empty"

        logger.info(f"✅ Successfully listed directory: {path}")

        return [TextContent(type="text", text=result)]

    except Exception as e:
        logger.error(f"❌ Error listing directory {path}: {e}")
        return [TextContent(type="text", text=f"Error listing directory: {str(e)}")]

async def _handle_calculator(args: Dict[str, Any]) -> List[types.TextContent]:
    """Calculator handler"""
    expression = args.get("expression")
    precision = args.get("precision", 2)

    if not expression:
        return [TextContent(type="text", text="Expression not specified")]

    try:
        # Safe evaluation with mathematical functions
        allowed_names = {
            'abs': abs, 'round': round, 'min': min, 'max': max,
            'sum': sum, 'pow': pow, 'sqrt': math.sqrt, 'sin': math.sin,
            'cos': math.cos, 'tan': math.tan, 'log': math.log,
            'pi': math.pi, 'e': math.e, 'ceil': math.ceil, 'floor': math.floor
        }

        # Create safe environment for eval
        code = compile(expression, "<string>", "eval")
        for name in code.co_names:
            if name not in allowed_names:
                return [TextContent(type="text", text=f"Invalid function in expression: {name}")]

        result = eval(code, {"__builtins__": {}}, allowed_names)

        if isinstance(result, float):
            formatted_result = f"{result:.{precision}f}"
        else:
            formatted_result = str(result)

        response = f"Calculation result '{expression}' = {formatted_result}"
        logger.info(f"✅ Successfully calculated: {expression} = {result}")

        return [TextContent(type="text", text=response)]

    except Exception as e:
        logger.error(f"❌ Error calculating {expression}: {e}")
        return [TextContent(type="text", text=f"Calculation error: {str(e)}")]

async def main():
    """Start MCP server"""
    logger.info("🚀 Starting fixed MCP Tools Server...")
    logger.info(f"📁 Working directory: {WORK_DIR}")

    # Initialize server
    async with stdio_server() as (read_stream, write_stream):
        init_options = InitializationOptions(
            server_name="mcp-tools-server-fixed",
            server_version="2.0.0",
            capabilities=app.get_capabilities(
                notification_options=NotificationOptions(),
                experimental_capabilities={}
            )
        )
        await app.run(read_stream, write_stream, init_options)

if __name__ == "__main__":
    asyncio.run(main())
