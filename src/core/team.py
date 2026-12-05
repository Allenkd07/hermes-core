"""
Agno Team coordinator, assembled from the active domains' manifests.

Each domain contributes agents (`AgentSpec`) together with the routing
instruction that tells the coordinator when to delegate to them. The core adds
only domain-neutral instructions. To add an agent, register it with
`@register_agent` and list it in its domain's `TeamSpec`; nothing here changes.
"""

from typing import Iterable, Optional

from agno.team import Team

from src.core.agents.registry import get_agent
from src.core.domain import Domain, get_active_domains
from src.utils.model_builder import build_model
from src.core.tools import selector_for

# Instructions that apply whatever the domain.
CORE_TEAM_INSTRUCTIONS = (
    "CRITICAL: When delegating, the tool parameter is named exactly 'task' (singular). NEVER use 'tasks'.",
)


def select_tools(domain: Domain, user_message: Optional[str]) -> Optional[list[str]]:
    """The domain's tools for this message; None = no filter (all tools)."""
    if not user_message or domain.tools is None:
        return None
    return selector_for(domain.tools).select(user_message)


def build_team(
    model=None,
    user_message: Optional[str] = None,
    email: Optional[str] = None,
    domains: Optional[Iterable[Domain]] = None,
) -> Team:
    domains = list(domains) if domains is not None else get_active_domains()
    if not domains:
        raise ValueError("build_team needs at least one domain")

    members, routing = [], []
    for domain in domains:
        # Select tools ONCE per domain and share them with its agents, instead
        # of running the LLM + embedding selector for every member.
        request_context = {"selected_tools": select_tools(domain, user_message), "email": email}
        for spec in domain.team.agents:
            kwargs = {arg: request_context[arg] for arg in spec.context_args}
            members.append(get_agent(spec.name)(model, **kwargs))
            routing.append(spec.routing_instruction)

    # With several domains the first one names the team and picks its model.
    lead = domains[0].team
    return Team(
        name=lead.name,
        mode="route",
        model=model or build_model(lead.model_function),
        members=members,
        instructions=[*routing, *CORE_TEAM_INSTRUCTIONS],
        add_history_to_context=False,
        markdown=True,
    )
