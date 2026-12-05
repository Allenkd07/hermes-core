"""NDJSON streaming contract the frontend depends on."""

import json
from types import SimpleNamespace

import pytest

import src.utils.streaming as streaming


def _chunk(event=None, content=None, **kw):
    return SimpleNamespace(event=event, content=content, **kw)


class FakeRunner:
    def __init__(self, chunks, members=None, error=None, name="Fake"):
        self._chunks = chunks
        self._error = error
        self.name = name
        self.model = SimpleNamespace(id="fake-model")
        if members is not None:
            self.members = members

    async def arun(self, message, messages=None, stream=True):
        for c in self._chunks:
            yield c
        if self._error:
            raise self._error


async def _collect(gen):
    return [json.loads(line) async for line in gen]


async def test_team_buffers_and_keeps_only_post_tool_content():
    member = SimpleNamespace(name="Member", model=SimpleNamespace(id="member-model"))
    runner = FakeRunner([
        _chunk("RunStarted", agent_name="Member"),
        _chunk("TeamRunContent", "I'll look that up..."),
        _chunk("ToolCallStarted", tool_name="get_weather"),
        _chunk("ToolCallCompleted", tool_name="get_weather"),
        _chunk("TeamRunContent", "It is "),
        _chunk("TeamRunContent", "42."),
    ], members=[member])

    events = await _collect(streaming.stream_team_run(runner, "q", [], "session-123"))
    assert [e["status"] for e in events] == ["tool_call", "tool_result", "streaming", "streaming", "success"]
    assert "".join(e["chunk"] for e in events if e["status"] == "streaming") == "It is 42."
    success = events[-1]
    assert success["agent"] == "Fake → Member"
    assert success["model"] == "member-model"
    assert success["tools_called"] == 1


async def test_bare_agent_streams_live():
    runner = FakeRunner([_chunk(None, "a"), _chunk(None, "b")])
    events = await _collect(streaming.stream_team_run(runner, "q", [], "s"))
    assert [e.get("chunk") for e in events[:2]] == ["a", "b"]
    assert events[-1]["status"] == "success"


async def test_overloaded_error_retries_with_factory(monkeypatch):
    monkeypatch.setattr(streaming, "_RETRY_DELAYS", [0, 0, 0])
    failing = FakeRunner([], error=RuntimeError("503 UNAVAILABLE"))
    ok = FakeRunner([_chunk(None, "done")])
    events = await _collect(streaming.stream_team_run(failing, "q", [], "s", runner_factory=lambda: ok))
    assert events[0]["status"] == "processing"
    assert events[-1]["status"] == "success"


async def test_rate_limit_rotates_key_and_retries(monkeypatch):
    rotations = []
    monkeypatch.setattr(streaming, "rotate_key", lambda: rotations.append(1) or True)
    failing = FakeRunner([], error=RuntimeError("429 Too Many Requests"))
    ok = FakeRunner([_chunk(None, "done")])
    events = await _collect(streaming.stream_team_run(failing, "q", [], "s", runner_factory=lambda: ok))
    assert rotations == [1]
    assert [e["status"] for e in events] == ["streaming", "success"]


async def test_rate_limit_with_no_spare_key_reports_error(monkeypatch):
    monkeypatch.setattr(streaming, "rotate_key", lambda: False)
    failing = FakeRunner([], error=RuntimeError("429 Too Many Requests"))
    events = await _collect(streaming.stream_team_run(failing, "q", [], "s", runner_factory=lambda: failing))
    assert events[-1]["status"] == "error"
    assert "Too many requests" in events[-1]["error"]


async def test_no_retry_after_bare_agent_already_streamed(monkeypatch):
    monkeypatch.setattr(streaming, "_RETRY_DELAYS", [0, 0, 0])
    factory_calls = []
    partial = FakeRunner([_chunk(None, "half an ans")], error=RuntimeError("503 UNAVAILABLE"))
    events = await _collect(streaming.stream_team_run(
        partial, "q", [], "s", runner_factory=lambda: factory_calls.append(1)))
    assert factory_calls == []  # retrying would duplicate visible output
    assert [e["status"] for e in events] == ["streaming", "error"]


async def test_retries_stop_after_max_attempts(monkeypatch):
    monkeypatch.setattr(streaming, "_RETRY_DELAYS", [0, 0, 0])
    built = []

    def factory():
        built.append(1)
        return FakeRunner([], error=RuntimeError("503 UNAVAILABLE"))

    events = await _collect(streaming.stream_team_run(factory(), "q", [], "s", runner_factory=factory))
    assert len(built) == 1 + streaming._MAX_RETRIES
    assert events[-1]["status"] == "error"


async def test_error_without_factory_is_friendly():
    runner = FakeRunner([], error=RuntimeError("boom"))
    events = await _collect(streaming.stream_team_run(runner, "q", [], "s"))
    assert events == [{
        "status": "error",
        "error": "Something went wrong while generating a response. Please try again.",
        "session_id": "s",
    }]


@pytest.mark.parametrize("chunk,expected", [
    (_chunk(tool_name="x"), "x"),
    (_chunk(tool="ToolExecution(function='get_forecast', args={})"), "get_forecast"),
    (_chunk(content="get_returns(city=1) completed in 0.2s"), "get_returns"),
    (_chunk(tool_calls=[{"function": {"name": "f"}}]), "f"),
])
def test_extract_tool_name(chunk, expected):
    assert streaming._extract_tool_name(chunk) == expected


def test_ndjson_line():
    assert streaming.ndjson_line(status="ok", n=1) == '{"status": "ok", "n": 1}\n'
