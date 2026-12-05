# Adding a domain

A domain pack is a Python package under `src/domains/<name>/` that describes itself to the core with a `Domain` manifest. The core never imports domain code directly: it loads the packages named in `HERMES_DOMAINS` and reads their manifests. `src/domains/example/` is the smallest complete pack — copy it as a starting point.

## 1. Create the package

```
src/domains/travel/
├── __init__.py       # build_domain() (kept import-light, see below)
├── domain.py         # the manifest
├── agents.py         # @register_agent factories
└── tensorzero.toml   # the pack's TensorZero functions
```

`__init__.py` only forwards to the manifest, so that importing a module of the pack (e.g. its config from a service) does not pull in the whole manifest:

```python
def build_domain():
    from src.domains.travel.domain import build_domain as _build
    return _build()
```

## 2. Write the agents

Agents are Agno `Agent` factories registered by name. The first argument is the model the team shares (or `None`); per-request values the team can pass are `selected_tools` and `email`, and the factory receives only those its `AgentSpec` asks for.

```python
from agno.agent import Agent
from src.core.agents.registry import register_agent
from src.utils.model_builder import build_model

@register_agent("travel_planner")
def build_travel_planner(model=None, selected_tools=None) -> Agent:
    return Agent(
        name="Travel Planner",
        model=model or build_model("travel_planner"),   # TensorZero function name
        tools=[...],
        instructions=["..."],
        markdown=True,
    )
```

Agent names must be unique across all active domains (startup fails otherwise).

## 3. Write the manifest

```python
from src.core.domain import AgentSpec, Domain, RouterSpec, TeamSpec

def build_domain() -> Domain:
    import src.domains.travel.agents  # noqa: F401  (runs @register_agent)

    return Domain(
        name="travel",                       # must equal the package name
        title="Travel Assistant API",        # app title when this domain is listed first
        team=TeamSpec(
            name="Travel Team",
            model_function="travel_team",    # TensorZero function of the coordinator
            agents=(
                AgentSpec("travel_planner",
                          "For itineraries and trip planning — delegate to 'travel-planner'.",
                          context_args=("selected_tools",)),
            ),
        ),
        routers=(RouterSpec(my_router, prefix="/api"),),
    )
```

Everything else is optional:

| Field | What it adds |
|---|---|
| `routers` | FastAPI routers (pages and APIs) |
| `static` | `StaticMount("/static", directory)` static files, mounted before any route |
| `jobs` | `JobSpec(name, run, interval_seconds, initial_delay_seconds)` background jobs, started and stopped with the app |
| `tools` | `ToolSelectionSpec`: per-message selection over an MCP tool registry (LLM router + embeddings + rules) |
| `chat_hooks` | async `hook(message) -> HookReply | None`, run before the team; the first reply wins |

If no active domain serves `GET /`, the core's generic chat page is shown there.

## 4. Register the TensorZero functions

Put every function the pack uses (`model_function`, `build_model("...")`, `function_name="..."`) in `src/domains/<name>/tensorzero.toml`, each with at least one variant using a model from the root `tensorzero.toml`. Prefix them with the domain (`travel_team`, `travel_planner`):

```toml
[functions.travel_team]
type = "chat"

[functions.travel_team.variants.default]
type = "chat_completion"
model = "primary_llm"
```

Build the gateway config for your domains with `python scripts/build_tensorzero_config.py` and point Docker at it with `TENSORZERO_CONFIG=./tensorzero.generated.toml`. The test suite fails on any function name that is not defined.

## 5. Optional building blocks

**MCP servers** — put an `mcp.json` in the pack and give agents its tools:

```python
from pathlib import Path
from src.core.mcp.resolver import MCPRegistry

MCP_SERVERS = MCPRegistry(Path(__file__).resolve().parent / "mcp.json")
get_mcp_tools = MCP_SERVERS.tools   # get_mcp_tools("bookings", include_tools=[...])
```

`mcp.json` lists `{"servers": {"bookings": {"default_url": "...", "url_env": "OPTIONAL_OVERRIDE_VAR"}}}`.

**Tool selection** — describe the tools in a registry JSON (`name`, `description` or `enriched_description`, `sample_questions`) and declare how to post-process the picks:

```python
from src.core.tools import GroupRule, ReplaceRule, RequiresRule, ToolSelectionSpec

TOOLS = ToolSelectionSpec(
    registry_path=PACK_DIR / "tools" / "registry.json",
    embeddings_path=PACK_DIR / "tools" / "embeddings.json",
    subject="travel",
    routing_rules="Use search_places to resolve a city before any hotel tool.",
    excluded=frozenset({"legacy_search"}),
    rules=(
        GroupRule(tools=("compare_hotels", "compare_flights")),
        RequiresRule(when=frozenset({"get_hotel_details"}), add=("search_places",)),
    ),
)
```

Then build the embeddings with `python scripts/refresh_tool_embeddings.py --domain travel` and commit both files.

**Scouts** — watch subjects on the web:

```python
from src.core.scout import ScoutEngine, ScoutTexts, Subject
from src.core.scout.adapters import HermesReportSource, LLMItemExtractor

class CityResolver:
    async def resolve(self, name: str) -> Subject:
        return Subject(id=None, name=name.title())

engine = ScoutEngine(
    resolver=CityResolver(),
    source=HermesReportSource("Find recent travel news about {name}. Focus: {query}",
                              function_name="travel_scout_web_agent"),
    extractor=LLMItemExtractor("Extract the news items as JSON from:\n{report}",
                               function_name="travel_scout_extractor"),
    texts=ScoutTexts(subject_label="city"),
)
```

Pass `repository=` with a `ScoutRepository(db, ScoutSchema(...))` if the pack must keep existing table names.

**Storage** — a repository creates its tables once on the shared database:

```python
from src.core.storage.database import get_database

class BookingRepository:
    def __init__(self, db=None):
        self.db = db or get_database()
        self.db.ensure_schema("travel.bookings", ("CREATE TABLE IF NOT EXISTS bookings (...)",))
```

**Settings** — read pack-specific environment variables inside the pack; shared ones come from `src/core/settings.py` (`get_settings()`).

## 6. Run and test

```bash
HERMES_DOMAINS=travel uvicorn src.api.main:app --reload            # alone
HERMES_DOMAINS=travel,example uvicorn src.api.main:app --reload    # together (the first one names the app and team)
pytest
```

Put the pack's tests in `tests/domains/<name>/` (each test folder can keep its own `snapshots/`).

Rules the core enforces at startup: unique domain, agent and job names; no two routes with the same method and path; every agent a manifest lists must be registered. Rules the tests enforce: the core never imports a domain; every TensorZero function exists; no source file is git-ignored.
