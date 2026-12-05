"""/api/chat flow: model resolution, persistence, retries and the chat-hook chain."""

import json

import pytest
from fastapi.testclient import TestClient

import src.api.routers.chat as chat_router
from src.api.main import app


def _events(resp):
    return [json.loads(line) for line in resp.text.splitlines() if line.strip()]


@pytest.fixture
def client(tmp_store):
    return TestClient(app)


def test_no_model_connected_returns_error(client, monkeypatch, tmp_store):
    async def no_model(_):
        return None

    monkeypatch.setattr(chat_router, "get_gemini_model", no_model)
    events = _events(client.post("/api/chat", json={"message": "hello", "session_id": "s1"}))
    assert [e["status"] for e in events] == ["processing", "error"]
    assert "Connect Gemini" in events[-1]["error"]
    assert tmp_store.list_sessions() == []  # nothing persisted on a failed turn


def test_full_llm_turn_persists_history(client, llm_turn, tmp_store):
    events = _events(client.post("/api/chat", json={"message": "hello", "session_id": "s1"}))
    assert events[-1]["status"] == "success"
    assert llm_turn["build"] == (llm_turn["model"], "hello", "u@x.y")
    assert llm_turn["history"] == [{"role": "user", "content": "hello"}]
    assert llm_turn["domains"] is app.state.domains  # team built from this app's domains
    assert tmp_store.get_messages("s1") == [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "Hi there"},
    ]


def test_byom_lookup_uses_gemini_id_and_passes_retry_factory(client, llm_turn):
    client.post("/api/chat", json={"message": "hello", "session_id": "s1", "gemini_id": "browser-42"})
    assert llm_turn["model_keys"] == ["browser-42"]
    assert llm_turn["token_keys"] == ["browser-42"]
    factory = llm_turn["factory"]
    assert factory is not None
    assert factory() == "TEAM"  # rebuilds the same team for a retry


def test_byom_lookup_falls_back_to_session_id(client, llm_turn):
    client.post("/api/chat", json={"message": "hello", "session_id": "s1"})
    assert llm_turn["model_keys"] == ["s1"]


# ---------------------------------------------------------------------------
# Generic hook chain (core), independent of the MF hook
# ---------------------------------------------------------------------------

def _app_with_hooks(*hooks):
    from src.api.main import create_app
    from src.core.domain import Domain, TeamSpec

    return create_app([Domain(name="hooks", title="Hooks", team=TeamSpec("H", "h_team", ()),
                              chat_hooks=tuple(hooks))])


def test_hook_reply_without_tool_skips_tool_events(tmp_store):
    from src.core.domain import HookReply

    async def answer(message):
        return HookReply(content=f"echo: {message}")

    events = _events(TestClient(_app_with_hooks(answer)).post("/api/chat", json={"message": "hi", "session_id": "s1"}))
    assert [e["status"] for e in events] == ["processing", "streaming", "success"]
    assert events[1]["chunk"] == "echo: hi" and events[-1]["tools_called"] == 0
    assert tmp_store.get_messages("s1")[-1] == {"role": "assistant", "content": "echo: hi"}


def test_failing_hook_is_skipped_and_order_is_respected(tmp_store):
    from src.core.domain import HookReply

    seen = []

    async def broken(message):
        seen.append("broken")
        raise RuntimeError("boom")

    async def passes(message):
        seen.append("passes")
        return None

    async def answers(message):
        seen.append("answers")
        return HookReply(content="from hook 3")

    async def never(message):
        seen.append("never")
        return HookReply(content="too late")

    app = _app_with_hooks(broken, passes, answers, never)
    events = _events(TestClient(app).post("/api/chat", json={"message": "hi", "session_id": "s1"}))
    assert seen == ["broken", "passes", "answers"]
    assert events[-2]["chunk"] == "from hook 3"
