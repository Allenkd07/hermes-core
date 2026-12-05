"""
Domain contract and loader.

A *domain* (e.g. a travel or support product) plugs into the core by describing itself with a
`Domain` manifest: the agents it adds to the team and how to route to them,
the HTTP routers it serves and the background jobs it runs. The core never
imports domain code directly; it only reads manifests.

Convention (this *is* the lookup table, no separate registry): the domain
named "x" is the package `src.domains.x`, which exposes
`build_domain() -> Domain`. Building the manifest is also what registers the
domain's agents, so agents exist exactly when their domain is loaded.

The active domains are a lazy, resettable singleton: resolved once per process
from HERMES_DOMAINS for code paths that have no app at hand (scripts, workers).
Request handlers use `request.app.state.domains` instead.
"""

import importlib
import os
import pkgutil
from pathlib import Path
from collections import Counter
from dataclasses import dataclass
from typing import Awaitable, Callable, Iterable, Optional

from fastapi import APIRouter

from src.core.scheduler import JobSpec
from src.core.tools.selector import ToolSelectionSpec

DEFAULT_DOMAINS = "example"
DOMAINS_PACKAGE = "src.domains"

# Per-request values the team can hand to an agent factory.
REQUEST_CONTEXT_ARGS = frozenset({"selected_tools", "email"})


@dataclass(frozen=True)
class AgentSpec:
    """One team member contributed by a domain.

    name                 key in the agent registry (`@register_agent(name)`)
    routing_instruction  tells the team coordinator when to delegate here
    context_args         per-request values the factory accepts, a subset of
                         REQUEST_CONTEXT_ARGS
    """

    name: str
    routing_instruction: str
    context_args: tuple[str, ...] = ()

    def __post_init__(self):
        unknown = set(self.context_args) - REQUEST_CONTEXT_ARGS
        if unknown:
            raise ValueError(f"Agent '{self.name}': unknown context_args {sorted(unknown)}")


@dataclass(frozen=True)
class TeamSpec:
    """How a domain's agents form a team.

    When several domains are active, their agents are merged into ONE team and
    the first domain's `name` and `model_function` are used for it.
    """

    name: str
    model_function: str  # TensorZero function used when no model is passed in
    agents: tuple[AgentSpec, ...]


@dataclass(frozen=True)
class RouterSpec:
    router: APIRouter
    prefix: str = ""


@dataclass(frozen=True)
class StaticMount:
    """A directory of static files served at `url_path` (e.g. "/static")."""

    url_path: str
    directory: Path


@dataclass(frozen=True)
class HookReply:
    """A complete chat answer produced by a hook, without running the team.

    tool_name  if set, the UI is shown this tool being called and returning
    """

    content: str
    tool_name: Optional[str] = None


# A chat hook sees the user's message before the team does. It returns a
# HookReply to answer directly, or None to pass. Hooks run in order (chain of
# responsibility); the first reply wins, and a hook that raises is skipped.
ChatHook = Callable[[str], Awaitable[Optional[HookReply]]]


@dataclass(frozen=True)
class Domain:
    name: str
    title: str  # FastAPI app title (the first active domain's is used)
    team: TeamSpec
    routers: tuple[RouterSpec, ...] = ()
    static: tuple[StaticMount, ...] = ()
    jobs: tuple[JobSpec, ...] = ()
    tools: Optional[ToolSelectionSpec] = None  # per-request tool selection for its agents
    chat_hooks: tuple[ChatHook, ...] = ()


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def available_domains() -> list[str]:
    """Names of all domain packages under src/domains/."""
    package = importlib.import_module(DOMAINS_PACKAGE)
    return sorted(m.name for m in pkgutil.iter_modules(package.__path__) if m.ispkg)


def load_domain(name: str) -> Domain:
    """Build the manifest of the domain package `src.domains.<name>`."""
    module_name = f"{DOMAINS_PACKAGE}.{name}"
    try:
        module = importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        if exc.name != module_name:
            raise  # a genuine import error inside the domain package
        raise KeyError(f"Domain '{name}' not found. Available: {available_domains()}") from None
    build = getattr(module, "build_domain", None)
    if build is None:
        raise TypeError(f"{module_name} must define build_domain() -> Domain")
    domain = build()
    if domain.name != name:
        raise ValueError(f"Package {module_name} builds a domain named '{domain.name}'")
    from src.core.agents.registry import AGENT_REGISTRY  # local: registry imports nothing from here

    missing = [a.name for a in domain.team.agents if a.name not in AGENT_REGISTRY]
    if missing:
        raise LookupError(f"Domain '{name}' lists agents that are not registered: {missing}. "
                          "Import their modules (running @register_agent) in build_domain().")
    return domain


def validate_domains(domains: Iterable[Domain]) -> list[Domain]:
    """Reject combinations that would collide when merged into one app/team."""
    domains = list(domains)
    if not domains:
        raise ValueError("At least one domain is required")

    def _dupes(values):
        return sorted(v for v, n in Counter(values).items() if n > 1)

    checks = {
        "domain names": [d.name for d in domains],
        "agents": [a.name for d in domains for a in d.team.agents],
        "jobs": [j.name for d in domains for j in d.jobs],
    }
    for what, values in checks.items():
        dupes = _dupes(values)
        if dupes:
            raise ValueError(f"Duplicate {what} across domains: {dupes}")
    return domains


def parse_domain_names(raw: Optional[str]) -> list[str]:
    names = [n.strip() for n in (raw or "").split(",") if n.strip()]
    if len(set(names)) != len(names):
        raise ValueError(f"Duplicate domain in HERMES_DOMAINS: {raw!r}")
    return names


# ---------------------------------------------------------------------------
# Active domains (lazy, resettable singleton)
# ---------------------------------------------------------------------------

_active: Optional[list[Domain]] = None


def get_active_domains() -> list[Domain]:
    """The domains named in HERMES_DOMAINS, loaded once per process."""
    global _active
    if _active is None:
        names = parse_domain_names(os.getenv("HERMES_DOMAINS", DEFAULT_DOMAINS))
        if not names:
            raise ValueError("HERMES_DOMAINS is empty; at least one domain is required")
        _active = validate_domains(load_domain(n) for n in names)
    return list(_active)


def reset_active_domains() -> None:
    global _active
    _active = None
