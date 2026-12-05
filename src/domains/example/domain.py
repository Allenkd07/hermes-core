"""
Example domain manifest — every field a domain can declare, kept minimal.

Optional fields not used here (see docs/adding-a-domain.md):
  static=(StaticMount(...),)   static files
  jobs=(JobSpec(...),)         recurring background jobs
  tools=ToolSelectionSpec(...) per-message tool selection over an MCP tool registry
"""

from typing import Optional

from fastapi import APIRouter

from src.core.domain import AgentSpec, Domain, HookReply, RouterSpec, TeamSpec

router = APIRouter(prefix="/example")


@router.get("/hello")
async def hello():
    return {"domain": "example", "message": "Hello from the example domain pack."}


async def ping_hook(message: str) -> Optional[HookReply]:
    """Answers "/ping" directly, without calling any model — shows how a domain
    can short-circuit the team (e.g. from a cache)."""
    if message.strip().lower() == "/ping":
        return HookReply(content="pong")
    return None


def build_domain() -> Domain:
    import src.domains.example.agents  # noqa: F401  (registers "example_assistant")

    return Domain(
        name="example",
        title="Hermes Core (example domain)",
        team=TeamSpec(
            name="Example Team",
            model_function="example_team",
            agents=(
                AgentSpec(
                    "example_assistant",
                    "For general questions that no other agent covers (small talk, dates and times, "
                    "general knowledge) — delegate to 'example-assistant'.",
                ),
            ),
        ),
        routers=(RouterSpec(router, prefix="/api"),),
        chat_hooks=(ping_hook,),
    )
