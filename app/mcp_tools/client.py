"""MCP client used by the web-research agent.

Each call starts the tool server as a subprocess over stdio, calls the tool, and shuts it down.
Simple and correct for a demo; a production system would keep one session open.
"""

import asyncio
import json
import os
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _server_params() -> StdioServerParameters:
    return StdioServerParameters(
        command=sys.executable,
        args=["-m", "app.mcp_tools.server"],
        # Pass the parent environment explicitly; otherwise API keys are not forwarded.
        env=dict(os.environ),
        cwd=str(PROJECT_ROOT),
    )


async def _call_web_search(query: str, max_results: int) -> list[dict]:
    async with stdio_client(_server_params()) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            result = await session.call_tool(
                "web_search", {"query": query, "max_results": max_results}
            )
            if result.isError:
                raise RuntimeError(f"MCP web_search failed: {result.content}")
            return json.loads(result.content[0].text)


def web_search(query: str, max_results: int = 5) -> list[dict]:
    """Synchronous entry point so it can be called from a sync LangGraph node."""
    return asyncio.run(_call_web_search(query, max_results))
