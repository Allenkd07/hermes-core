"""
Shared test setup. Everything at module level runs BEFORE any `src` module is
imported, which is what makes the isolation below effective:

1. `.env` is never loaded (load_dotenv becomes a no-op) and every variable the
   app reads is pinned, so no developer key or URL leaks into a test run.
2. All SQLite / key files the app creates at import time go to a throwaway dir.
3. Outbound network is blocked for the whole session, sync and asyncio paths.
"""

import asyncio
import asyncio.base_events
import asyncio.proactor_events
import asyncio.selector_events
import json
import os
import socket
import tempfile
import threading
from pathlib import Path

import dotenv
import pytest

# ---------------------------------------------------------------------------
# 1. Environment
# ---------------------------------------------------------------------------

dotenv.load_dotenv = lambda *args, **kwargs: False

_TMP_DIR = Path(tempfile.mkdtemp(prefix="hermes-core-tests-"))

_TEST_ENV = {
    "LLM_API_KEY": "test-llm-key",
    "LLM_MODEL": "test-model",
    "LLM_BASE_URL": "http://tensorzero.test/openai/v1",
    "LLM_PRIMARY_KEY": "",
    "EMBEDDING_API_KEY": "",
    "EMBEDDING_BASE_URL": "http://embeddings.test/v1",
    "EMBEDDING_MODEL": "test-embed",
    "ROUTER_LLM_API_KEY": "",
    "ROUTER_LLM_BASE_URL": "",
    "ROUTER_LLM_MODEL": "",
    "TOOL_LLM_API_KEY": "",
    "TOOL_LLM_BASE_URL": "",
    "TOOL_LLM_MODEL": "",
    "TAVILY_API_KEY": "",
    "GOOGLE_CLIENT_ID": "",
    "GOOGLE_CLIENT_SECRET": "",
    "GOOGLE_REDIRECT_URI": "http://redirect.test/callback",
    "GEMINI_MODEL": "test-gemini",
    "GEMINI_API_KEY": "",
    "BYOM_ENCRYPTION_KEY": "",
    "CORS_ORIGINS": "*",
    "HERMES_DOMAINS": "example",
    "AGNO_TELEMETRY": "false",
    "AGNO_DEBUG": "false",
    "CHAT_DB_PATH": str(_TMP_DIR / "chat_sessions.db"),
    "BYOM_DB_FILE": str(_TMP_DIR / "byom_tokens.db"),
    "BYOM_KEY_FILE": str(_TMP_DIR / ".byom_key"),
}
os.environ.update(_TEST_ENV)

# ---------------------------------------------------------------------------
# 2. Network guard (session-wide, active before any src import)
# ---------------------------------------------------------------------------

_pairing = threading.local()


def _blocked(target):
    raise RuntimeError(f"Network access blocked in tests (tried {target!r})")


_real_socketpair = socket.socketpair


def _socketpair(*args, **kwargs):
    # On Windows socketpair() is emulated with a loopback connect; asyncio's
    # self-pipe relies on it. This is the only connect the guard lets through.
    _pairing.active = True
    try:
        return _real_socketpair(*args, **kwargs)
    finally:
        _pairing.active = False


_real_connect = socket.socket.connect
_real_connect_ex = socket.socket.connect_ex


def _guard_sync(real):
    def connect(self, address, *args, **kwargs):
        if getattr(_pairing, "active", False):
            return real(self, address, *args, **kwargs)
        _blocked(address)
    return connect


def _blocked_getaddrinfo(host, *args, **kwargs):
    _blocked(host)


async def _blocked_async(self, *args, **kwargs):
    _blocked(args[:2] or kwargs)


socket.socketpair = _socketpair
socket.socket.connect = _guard_sync(_real_connect)
socket.socket.connect_ex = _guard_sync(_real_connect_ex)
socket.getaddrinfo = _blocked_getaddrinfo
# asyncio paths that never touch socket.connect (e.g. Proactor's ConnectEx).
asyncio.base_events.BaseEventLoop.create_connection = _blocked_async
asyncio.base_events.BaseEventLoop.getaddrinfo = _blocked_async
asyncio.selector_events.BaseSelectorEventLoop.sock_connect = _blocked_async
asyncio.proactor_events.BaseProactorEventLoop.sock_connect = _blocked_async

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def snapshot(request):
    """Golden JSON files in a `snapshots/` folder next to the test file.
    Regenerate with UPDATE_SNAPSHOTS=1 and review the diff."""
    snapshot_dir = Path(request.path).parent / "snapshots"

    def check(name: str, value):
        path = snapshot_dir / f"{name}.json"
        normalized = json.loads(json.dumps(value, default=str))
        if os.getenv("UPDATE_SNAPSHOTS") == "1":
            snapshot_dir.mkdir(exist_ok=True)
            path.write_text(json.dumps(normalized, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            return
        assert path.exists(), f"Snapshot {path.name} missing — run with UPDATE_SNAPSHOTS=1 to create it"
        expected = json.loads(path.read_text(encoding="utf-8"))
        assert normalized == expected, f"Snapshot mismatch for {name!r}"

    return check


@pytest.fixture(autouse=True)
def _reset_process_singletons():
    """Settings and tool selectors are cached per process; start each test clean
    so monkeypatched env vars take effect."""
    from src.core.settings import reset_settings
    from src.core.tools import reset_selectors

    reset_settings()
    reset_selectors()
    yield
    reset_settings()
    reset_selectors()


@pytest.fixture
def tmp_db(tmp_path):
    """A per-test SQLite file, installed as THE database for the test's duration,
    so every repository (and every route using one) reads and writes it."""
    from src.core.storage import Database, reset_database, set_database

    db = Database(tmp_path / "test.db")
    set_database(db)
    yield db
    reset_database()


@pytest.fixture
def tmp_store(tmp_db):
    """The session repository on the per-test database."""
    from src.core.storage import session_repository

    return session_repository(tmp_db)


@pytest.fixture
def llm_turn(monkeypatch):
    """Fake the Gemini model + team + stream of /api/chat; records every lookup and call."""
    import src.api.routers.chat as chat_router

    rec = {"model_keys": [], "token_keys": [], "build": None, "factory": None, "history": None}
    model = object()

    async def fake_model(key):
        rec["model_keys"].append(key)
        return model

    def fake_tokens(key):
        rec["token_keys"].append(key)
        return {"email": "u@x.y"}

    def fake_build_team(model=None, user_message=None, email=None, domains=None):
        rec["build"] = (model, user_message, email)
        rec["domains"] = domains
        return "TEAM"

    async def fake_stream(team, message, history, session_id, runner_factory=None):
        assert team == "TEAM"
        rec["history"] = history
        rec["factory"] = runner_factory
        yield chat_router.ndjson_line(status="streaming", chunk="Hi ")
        yield chat_router.ndjson_line(status="streaming", chunk="there")
        yield chat_router.ndjson_line(status="success", session_id=session_id)

    monkeypatch.setattr(chat_router, "get_gemini_model", fake_model)
    monkeypatch.setattr(chat_router, "_load_tokens", fake_tokens)
    monkeypatch.setattr(chat_router, "build_team", fake_build_team)
    monkeypatch.setattr(chat_router, "stream_team_run", fake_stream)
    rec["model"] = model
    return rec
