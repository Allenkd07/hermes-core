"""MCP registry: server lookup and the url_env override."""

import json

import pytest

from src.core.mcp.resolver import MCPRegistry


@pytest.fixture
def registry(tmp_path):
    path = tmp_path / "mcp.json"
    path.write_text(json.dumps({"servers": {
        "plain": {"default_url": "https://example.test/plain"},
        "overridable": {"default_url": "https://example.test/default", "url_env": "TEST_MCP_URL",
                        "transport": "sse"},
    }}), encoding="utf-8")
    return MCPRegistry(path)


def test_default_url_used_without_override(registry):
    tools = registry.tools("plain")
    assert tools.url == "https://example.test/plain"
    assert tools.transport == "streamable-http"


def test_url_env_override_is_honoured(registry, monkeypatch):
    monkeypatch.setenv("TEST_MCP_URL", "http://mcp.internal/bookings")
    tools = registry.tools("overridable")
    assert tools.url == "http://mcp.internal/bookings"
    assert tools.transport == "sse"


def test_empty_override_is_used_not_silently_replaced(registry, monkeypatch):
    """Same as before the refactor: a variable that is set but empty wins, so a
    misconfigured deployment fails instead of quietly calling the public URL."""
    monkeypatch.setenv("TEST_MCP_URL", "")
    assert registry.url("overridable") == ""


def test_unset_override_falls_back_to_default(registry, monkeypatch):
    monkeypatch.delenv("TEST_MCP_URL", raising=False)
    assert registry.url("overridable") == "https://example.test/default"


def test_include_takes_precedence_over_exclude(registry):
    tools = registry.tools("plain", include_tools=["a"], exclude_tools=["b"])
    assert list(tools.include_tools) == ["a"] and not tools.exclude_tools


def test_unknown_server_lists_available(registry):
    with pytest.raises(ValueError, match="plain"):
        registry.tools("nope")
