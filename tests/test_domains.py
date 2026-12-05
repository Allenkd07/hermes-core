"""Domain contract, loader, app factory and scheduler."""

import asyncio
import json
import sys
import types

import pytest
from agno.agent import Agent
from agno.models.openai import OpenAIChat
from fastapi import APIRouter
from fastapi.testclient import TestClient

import src.core.domain as domain_mod
from src.core.agents.registry import AGENT_REGISTRY, get_agent, register_agent
from src.core.domain import (
    AgentSpec, Domain, RouterSpec, TeamSpec, available_domains, get_active_domains,
    load_domain, parse_domain_names, reset_active_domains, validate_domains,
)
from src.core.scheduler import JobSpec, start_jobs, stop_jobs



@pytest.fixture(autouse=True)
def _isolate_state():
    """Load every real domain first (agents register once per process, when their
    module is first imported), then undo whatever a test adds on top."""
    for name in available_domains():
        load_domain(name)
    agents_before, active_before = dict(AGENT_REGISTRY), domain_mod._active
    yield
    AGENT_REGISTRY.clear()
    AGENT_REGISTRY.update(agents_before)
    domain_mod._active = active_before


# ---------------------------------------------------------------------------
# A tiny test domain (no real pack needed)
# ---------------------------------------------------------------------------

def _build_echo(model=None, **_):
    return Agent(name="Echo Agent", model=model, instructions=["Repeat the user."])


def _echo_domain(job_log=None, name="echo", agent="echo") -> Domain:
    if agent not in AGENT_REGISTRY:
        register_agent(agent)(_build_echo)

    router = APIRouter(prefix=f"/{name}")

    @router.get("/ping")
    async def ping():
        return {"pong": True}

    jobs = ()
    if job_log is not None:
        async def tick():
            job_log.append("tick")
        jobs = (JobSpec(name=f"{name}_tick", run=tick, interval_seconds=0.01),)

    return Domain(
        name=name,
        title="Echo API",
        team=TeamSpec(name="Echo Team", model_function="echo_team",
                      agents=(AgentSpec(agent, "Delegate everything to 'echo-agent'."),)),
        routers=(RouterSpec(router, prefix="/api"),),
        jobs=jobs,
    )


@pytest.fixture
def echo_package(monkeypatch):
    """Expose the echo domain as the package src.domains.echo."""
    module = types.ModuleType("src.domains.echo")
    module.build_domain = _echo_domain
    monkeypatch.setitem(sys.modules, "src.domains.echo", module)
    return module


# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------

def test_example_domain_loads_by_convention():
    assert "example" in available_domains()
    domain = load_domain("example")
    assert domain.name == "example"
    assert [a.name for a in domain.team.agents] == ["example_assistant"]


def test_loading_a_domain_registers_its_agents():
    load_domain("example")
    get_agent("example_assistant")
    # Nothing orphaned: every registered agent belongs to some domain's team.
    declared = {a.name for d in available_domains() for a in load_domain(d).team.agents}
    assert {"example_assistant"} <= set(AGENT_REGISTRY) <= declared


def test_manifest_context_args_are_accepted_by_factories():
    """Every available pack: each requested request value is a factory parameter."""
    import inspect

    for spec in (a for d in available_domains() for a in load_domain(d).team.agents):
        params = inspect.signature(get_agent(spec.name)).parameters
        for arg in spec.context_args:
            assert arg in params, f"{spec.name} factory does not accept {arg}"


def test_unknown_context_arg_is_rejected_at_definition():
    with pytest.raises(ValueError, match="unknown context_args"):
        AgentSpec("x", "route", context_args=("selected_tool",))


def test_unknown_domain_raises_with_available_list():
    with pytest.raises(KeyError, match="example"):
        load_domain("does_not_exist")


def test_package_without_build_domain_is_rejected(monkeypatch):
    monkeypatch.setitem(sys.modules, "src.domains.empty", types.ModuleType("src.domains.empty"))
    with pytest.raises(TypeError, match="build_domain"):
        load_domain("empty")


def test_domain_name_must_match_package(monkeypatch):
    module = types.ModuleType("src.domains.alias")
    module.build_domain = _echo_domain  # builds a domain named "echo"
    monkeypatch.setitem(sys.modules, "src.domains.alias", module)
    with pytest.raises(ValueError, match="named 'echo'"):
        load_domain("alias")


def test_duplicate_agent_registration_is_rejected():
    with pytest.raises(ValueError, match="already registered"):
        @register_agent("example_assistant")
        def impostor(model=None):
            return None


@pytest.mark.parametrize("raw,expected", [
    ("example", ["example"]),
    (" a , b ,", ["a", "b"]),
    ("", []),
    (None, []),
])
def test_parse_domain_names(raw, expected):
    assert parse_domain_names(raw) == expected


def test_parse_domain_names_rejects_duplicates():
    with pytest.raises(ValueError):
        parse_domain_names("a,a")


def test_active_domains_come_from_env(monkeypatch, echo_package):
    monkeypatch.setenv("HERMES_DOMAINS", "echo")
    reset_active_domains()
    assert [d.name for d in get_active_domains()] == ["echo"]


def test_empty_env_is_an_error(monkeypatch):
    monkeypatch.setenv("HERMES_DOMAINS", " , ")
    reset_active_domains()
    with pytest.raises(ValueError, match="empty"):
        get_active_domains()


# ---------------------------------------------------------------------------
# Validation of domain combinations
# ---------------------------------------------------------------------------

def test_duplicate_agent_names_across_domains_rejected():
    a = _echo_domain(name="a", agent="shared")
    b = _echo_domain(name="b", agent="shared")
    with pytest.raises(ValueError, match="Duplicate agents.*shared"):
        validate_domains([a, b])


def test_duplicate_job_names_rejected():
    a = _echo_domain(job_log=[], name="a", agent="a_agent")
    b = Domain(name="b", title="B", team=TeamSpec("B", "b_team", ()), jobs=a.jobs)
    with pytest.raises(ValueError, match="Duplicate jobs"):
        validate_domains([a, b])


def test_duplicate_domains_rejected():
    with pytest.raises(ValueError, match="Duplicate domain names"):
        validate_domains([_echo_domain(), _echo_domain()])


def test_route_collision_is_a_startup_error():
    from src.api.main import create_app

    clash = APIRouter()

    @clash.get("/health")
    async def other_health():
        return {}

    domain = Domain(name="clash", title="Clash", team=TeamSpec("C", "c_team", ()),
                    routers=(RouterSpec(clash, prefix="/api"),))
    with pytest.raises(ValueError, match="GET /api/health is declared twice"):
        create_app([domain])


# ---------------------------------------------------------------------------
# Team + app factory with a non-MF domain
# ---------------------------------------------------------------------------

def test_team_from_a_non_mf_domain():
    from src.core.team import build_team

    team = build_team(model=OpenAIChat(id="fake", api_key="k"), domains=[_echo_domain()])
    assert team.name == "Echo Team"
    assert [m.name for m in team.members] == ["Echo Agent"]
    assert team.instructions[0] == "Delegate everything to 'echo-agent'."
    assert team.instructions[-1].startswith("CRITICAL")


def test_team_model_function_comes_from_manifest():
    from src.core.team import build_team

    team = build_team(model=None, domains=[_echo_domain()])
    assert team.model.id == "tensorzero::function_name::echo_team"


def test_multiple_domains_merge_members_lead_names_team():
    from src.core.team import build_team

    team = build_team(model=OpenAIChat(id="fake", api_key="k"),
                      domains=[_echo_domain(), load_domain("example")])
    assert team.name == "Echo Team"
    assert [m.name for m in team.members] == ["Echo Agent", "Example Assistant"]


def test_create_app_with_only_a_test_domain():
    from src.api.main import create_app

    app = create_app([_echo_domain()])
    paths = {r.path for r in app.routes}
    assert app.title == "Echo API"
    assert "/api/echo/ping" in paths
    assert {"/api/chat", "/api/health", "/api/sessions"} <= paths      # core routes
    assert "/api/example/hello" not in paths                           # no other pack's routes
    assert TestClient(app).get("/api/echo/ping").json() == {"pong": True}


def test_two_apps_keep_their_own_domains(monkeypatch, tmp_store):
    """Building a second app must not change what the first app's chat uses."""
    import src.api.routers.chat as chat_router
    from src.api.main import app as default_app, create_app

    echo_app = create_app([_echo_domain()])
    seen = []

    async def fake_model(_):
        return object()

    def fake_build_team(model=None, user_message=None, email=None, domains=None):
        seen.append([d.name for d in domains])
        return "TEAM"

    async def fake_stream(team, message, history, session_id, runner_factory=None):
        yield chat_router.ndjson_line(status="success", session_id=session_id)

    monkeypatch.setattr(chat_router, "get_gemini_model", fake_model)
    monkeypatch.setattr(chat_router, "_load_tokens", lambda _: {})
    monkeypatch.setattr(chat_router, "build_team", fake_build_team)
    monkeypatch.setattr(chat_router, "stream_team_run", fake_stream)

    for client in (TestClient(default_app), TestClient(echo_app), TestClient(default_app)):
        resp = client.post("/api/chat", json={"message": "hello", "session_id": "s"})
        assert json.loads(resp.text.splitlines()[-1])["status"] == "success"
    assert seen == [["example"], ["echo"], ["example"]]


def test_lifespan_runs_domain_jobs_and_stops_them():
    import time

    from src.api.main import create_app

    log = []
    app = create_app([_echo_domain(job_log=log)])
    with TestClient(app):
        deadline = time.monotonic() + 5
        while len(log) < 2 and time.monotonic() < deadline:
            time.sleep(0.01)
    assert len(log) >= 2
    count = len(log)
    time.sleep(0.05)
    assert len(log) == count  # stopped on shutdown


# ---------------------------------------------------------------------------
# Scheduler
# ---------------------------------------------------------------------------

async def _wait_until(condition, timeout=5.0):
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while not condition() and loop.time() < deadline:
        await asyncio.sleep(0.001)


async def test_job_repeats_and_survives_failures():
    calls = []

    async def flaky():
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("first run fails")

    tasks = start_jobs([JobSpec(name="flaky", run=flaky, interval_seconds=0)])
    await _wait_until(lambda: len(calls) >= 3)
    await stop_jobs(tasks)
    assert len(calls) >= 3
    assert all(t.done() for t in tasks)


async def test_initial_delay_is_respected():
    calls = []

    async def run():
        calls.append(1)

    tasks = start_jobs([JobSpec(name="late", run=run, interval_seconds=0, initial_delay_seconds=10)])
    await asyncio.sleep(0.02)
    await stop_jobs(tasks)
    assert calls == []


async def test_stop_does_not_hang_on_a_job_that_ignores_cancellation(caplog):
    release = asyncio.Event()

    async def stubborn():
        try:
            await asyncio.sleep(3600)
        except asyncio.CancelledError:
            await release.wait()  # swallows the cancel and keeps going

    tasks = start_jobs([JobSpec(name="stubborn", run=stubborn, interval_seconds=0)])
    await asyncio.sleep(0.01)
    await asyncio.wait_for(stop_jobs(tasks, timeout=0.05), timeout=2)
    assert "did not stop" in caplog.text
    release.set()
    for t in tasks:
        t.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)


@pytest.fixture
def static_app(tmp_path):
    from src.api.main import create_app
    from src.core.domain import StaticMount

    (tmp_path / "logo.svg").write_text("<svg/>", encoding="utf-8")
    catch_all = APIRouter()

    @catch_all.get("/{path:path}")
    async def spa_fallback(path: str):
        return {"fallback": path}

    domain = Domain(name="site", title="Site", team=TeamSpec("S", "s_team", ()),
                    routers=(RouterSpec(catch_all),), static=(StaticMount("/static", tmp_path),))
    return create_app([domain]), tmp_path


def test_static_files_come_from_the_domain(static_app):
    from pathlib import Path

    from src.api.main import create_app

    app, folder = static_app
    mounts = [r for r in app.routes if r.path == "/static"]
    assert len(mounts) == 1 and Path(mounts[0].app.directory) == folder
    assert mounts[0].name == "static"  # url_for("static", path=...) works
    assert app.url_path_for("static", path="logo.svg") == "/static/logo.svg"
    assert not [r for r in create_app([_echo_domain()]).routes if r.path == "/static"]


def test_static_is_mounted_before_any_route(static_app):
    """A domain's catch-all route cannot shadow its static files."""
    app, _ = static_app
    client = TestClient(app)
    assert client.get("/static/logo.svg").text == "<svg/>"
    assert client.get("/anything").json() == {"fallback": "anything"}
