"""
MCP server registry: reads an `mcp.json` and builds MCPTools for its servers.

Each domain owns its own `mcp.json` and creates one `MCPRegistry` for it
(`MCPRegistry(Path(__file__).parent / "mcp.json")`); the core knows no server names.

mcp.json format:
    {"servers": {"<name>": {"default_url": "...", "transport": "streamable-http",
                            "url_env": "OPTIONAL_ENV_VAR_OVERRIDING_THE_URL"}}}

URL resolution: if the entry names a `url_env` variable and it is SET (even to
an empty string, which then fails loudly rather than silently using the public
default), its value; otherwise `default_url`.
"""

import json
import os
from pathlib import Path
from typing import Optional

from agno.tools.mcp import MCPTools


class MCPRegistry:
    def __init__(self, path: Path):
        self.path = path
        self._servers: Optional[dict] = None

    @property
    def servers(self) -> dict:
        if self._servers is None:  # read once, on first use
            with open(self.path, encoding="utf-8") as f:
                self._servers = json.load(f).get("servers", {})
        return self._servers

    def _entry(self, server_name: str) -> dict:
        if server_name not in self.servers:
            raise ValueError(f"MCP server '{server_name}' not in {self.path.name}. Available: {list(self.servers)}")
        return self.servers[server_name]

    def url(self, server_name: str) -> str:
        return self._url(self._entry(server_name))

    @staticmethod
    def _url(entry: dict) -> str:
        env_var = entry.get("url_env")
        if env_var:
            return os.getenv(env_var, entry["default_url"])
        return entry["default_url"]

    def tools(
        self,
        server_name: str,
        include_tools: Optional[list[str]] = None,
        exclude_tools: Optional[list[str]] = None,
    ) -> MCPTools:
        """MCPTools for the named server.

        include_tools limits which tools the agent sees; exclude_tools removes
        some from the full list. include_tools takes precedence.
        """
        entry = self._entry(server_name)
        kwargs: dict = {
            "url": self._url(entry),
            "transport": entry.get("transport", "streamable-http"),
            "timeout_seconds": 60,
        }
        if include_tools:
            kwargs["include_tools"] = include_tools
        elif exclude_tools:
            kwargs["exclude_tools"] = exclude_tools
        return MCPTools(**kwargs)

    def list_servers(self) -> list[str]:
        return list(self.servers)
