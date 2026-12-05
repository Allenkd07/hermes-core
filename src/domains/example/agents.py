"""The example domain's agent: a general assistant with one local tool."""

from datetime import datetime, timezone

from agno.agent import Agent

from src.core.agents.registry import register_agent
from src.utils.logger import is_debug_mode
from src.utils.model_builder import build_model


def current_utc_time() -> str:
    """Return the current date and time in UTC (ISO 8601)."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@register_agent("example_assistant")
def build_example_assistant(model=None, **_request_context) -> Agent:
    # **_request_context: this agent declares no context_args, but accepting
    # extra keywords keeps the factory compatible if it ever does.
    return Agent(
        name="Example Assistant",
        model=model or build_model("example_assistant"),
        tools=[current_utc_time],
        instructions=[
            "You are a concise, friendly general-purpose assistant.",
            "Use the current_utc_time tool whenever the answer depends on today's date or time.",
        ],
        add_history_to_context=False,
        markdown=True,
        debug_mode=is_debug_mode(),
    )
