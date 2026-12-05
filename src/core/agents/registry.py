"""
Agent registry — lightweight decorator-based plugin system.

Usage:
    @register_agent("my_agent")
    def build_my_agent(model) -> Agent:
        return Agent(...)

    agent = get_agent("my_agent")(model)
"""

from typing import Callable
from agno.agent import Agent

AGENT_REGISTRY: dict[str, Callable] = {}


def register_agent(name: str):
    """Decorator that registers an agent factory function by name.

    Several domains share this registry, so registering a different factory
    under an existing name is an error instead of a silent overwrite.
    """
    def decorator(fn: Callable) -> Callable:
        existing = AGENT_REGISTRY.get(name)
        if existing is not None and existing is not fn:
            raise ValueError(
                f"Agent '{name}' is already registered by {existing.__module__}.{existing.__qualname__}")
        AGENT_REGISTRY[name] = fn
        return fn
    return decorator


def get_agent(name: str) -> Callable:
    """Return the factory function for a registered agent."""
    if name not in AGENT_REGISTRY:
        raise KeyError(
            f"Agent '{name}' not registered. Available: {list(AGENT_REGISTRY)} "
            "(agents are registered when their domain is loaded)")
    return AGENT_REGISTRY[name]


def list_agents() -> list[str]:
    """Return names of all registered agents."""
    return list(AGENT_REGISTRY.keys())
