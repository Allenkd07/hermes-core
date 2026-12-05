"""The example pack, the generic chat page, and a process that loads nothing else."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from agno.models.openai import OpenAIChat
from fastapi.testclient import TestClient

from src.core.domain import available_domains, load_domain

ROOT = Path(__file__).parent.parent


@pytest.fixture
def example_app(tmp_db):
    from src.api.main import create_app

    return create_app([load_domain("example")])


def test_example_is_discovered():
    assert "example" in available_domains()


def test_example_team():
    from src.core.team import build_team

    team = build_team(model=OpenAIChat(id="fake", api_key="k"), domains=[load_domain("example")])
    assert team.name == "Example Team"
    assert [m.name for m in team.members] == ["Example Assistant"]
    assert [getattr(t, "__name__", None) for t in team.members[0].tools] == ["current_utc_time"]


def test_example_routes_and_generic_page(example_app):
    client = TestClient(example_app)
    assert client.get("/api/example/hello").json()["domain"] == "example"
    page = client.get("/")
    assert page.status_code == 200
    assert "<title>Hermes Core (example domain)</title>" in page.text
    assert "/api/chat" in page.text and "/auth/google/status/" in page.text
    paths = {r.path for r in example_app.routes}
    assert "/static" not in paths and all(p.startswith(("/api", "/auth", "/docs", "/redoc", "/openapi")) or p == "/"
                                          for p in paths)  # core + example routes only


def test_generic_page_is_not_mounted_when_a_domain_serves_home():
    from fastapi import APIRouter

    from src.api.main import create_app
    from src.core.domain import Domain, RouterSpec, TeamSpec

    home = APIRouter()

    @home.get("/")
    async def own_home():
        return {"home": "domain"}

    app = create_app([Domain(name="site", title="Site", team=TeamSpec("S", "s_team", ()),
                             routers=(RouterSpec(home),))])
    homes = [r for r in app.routes if getattr(r, "path", None) == "/"]
    assert len(homes) == 1 and homes[0].endpoint is own_home


def test_ping_hook_answers_without_a_model(example_app, tmp_store):
    lines = TestClient(example_app).post("/api/chat", json={"message": "/ping", "session_id": "s1"}).text
    events = [json.loads(line) for line in lines.splitlines() if line.strip()]
    assert [e["status"] for e in events] == ["processing", "streaming", "success"]
    assert events[1]["chunk"] == "pong"
    assert tmp_store.get_messages("s1")[-1] == {"role": "assistant", "content": "pong"}


def test_example_only_process_imports_no_other_pack():
    """Fresh interpreter, HERMES_DOMAINS=example: build the default app and make
    sure no other domain pack was imported along the way."""
    code = (
        "import sys; from src.api.main import app; "
        "other = sorted(m for m in sys.modules if m.startswith('src.domains.') "
        "and not m.startswith('src.domains.example')); "
        "print(app.title); print(other)"
    )
    env = {**os.environ, "HERMES_DOMAINS": "example"}
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT, env=env)
    assert out.returncode == 0, out.stderr[-2000:]
    title, modules = out.stdout.strip().splitlines()[-2:]
    assert title == "Hermes Core (example domain)"
    assert modules == "[]"
