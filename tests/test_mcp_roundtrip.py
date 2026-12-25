from app.mcp_tools.client import web_search


def test_web_search_round_trips_over_mcp_stdio(monkeypatch):
    # Empty key makes the server return [] without any network call.
    # The test still exercises the real subprocess + MCP protocol path.
    monkeypatch.setenv("TAVILY_API_KEY", "")
    assert web_search("anything at all", 3) == []
