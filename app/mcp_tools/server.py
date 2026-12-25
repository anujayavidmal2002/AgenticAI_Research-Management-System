"""MCP tool server. Run with: python -m app.mcp_tools.server (stdio transport).

The research agent connects to this process as an MCP client and calls its tools.
Tools live here, not inside the agent, so any MCP-compatible client can reuse them.
"""

import json

import httpx
from mcp.server.fastmcp import FastMCP

from app.config import get_settings

mcp = FastMCP("research-tools")


@mcp.tool()
def web_search(query: str, max_results: int = 5) -> str:
    """Search the web. Returns a JSON list of {title, url, snippet}. Empty list if no provider key is set."""
    api_key = get_settings().tavily_api_key
    if not api_key:
        return json.dumps([])

    resp = httpx.post(
        "https://api.tavily.com/search",
        json={"api_key": api_key, "query": query, "max_results": max_results},
        timeout=20,
    )
    resp.raise_for_status()
    results = [
        {
            "title": item.get("title", ""),
            "url": item.get("url", ""),
            "snippet": item.get("content", ""),
        }
        for item in resp.json().get("results", [])
    ]
    return json.dumps(results)


if __name__ == "__main__":
    mcp.run()  # stdio transport
