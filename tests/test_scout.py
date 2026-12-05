"""Scout engine and adapters (core), with fake resolver/source/extractor."""

import pytest
from fastapi.testclient import TestClient

from src.core.scout import ScoutEngine, ScoutTexts, Subject, scout_repository
from src.core.scout.adapters import LLMItemExtractor, _strip_code_fence


class FakeResolver:
    def __init__(self, subject_id="ACME", name="Acme Corp"):
        self.subject = Subject(subject_id, name)

    async def resolve(self, name):
        return self.subject


class FakeSource:
    def __init__(self, report="report"):
        self.report = report
        self.calls = []

    async def fetch_report(self, subject_name, query):
        self.calls.append((subject_name, query))
        if isinstance(self.report, Exception):
            raise self.report
        return self.report


class FakeExtractor:
    def __init__(self, items=None):
        self.items = items if items is not None else [{"title": "T1", "content": "c", "published_at": "2026-01-01"}]

    async def extract(self, report):
        return list(self.items)


@pytest.fixture
def tavily(monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "tvly-test")


def _engine(**kw):
    return ScoutEngine(
        resolver=kw.get("resolver", FakeResolver()),
        source=kw.get("source", FakeSource()),
        extractor=kw.get("extractor", FakeExtractor()),
        texts=kw.get("texts", ScoutTexts(subject_label="company", id_label="ticker",
                                         default_query="Watch '{name}'.")),
    )


async def test_create_requires_tavily(tmp_db):
    assert (await _engine().create("x")).startswith("Error: TAVILY_API_KEY is not set")


async def test_create_registers_and_runs_first_sync(tmp_db, tavily):
    source = FakeSource()
    msg = await _engine(source=source).create("acme")
    scouts = scout_repository().list_scouts()
    assert len(scouts) == 1 and scouts[0]["subject_id"] == "ACME" and scouts[0]["query"] == "Watch 'Acme Corp'."
    assert source.calls == [("Acme Corp", "Watch 'Acme Corp'.")]
    assert msg == (f"Successfully created Hermes news scout for company 'Acme Corp' (ticker: ACME) with ID "
                   f"{scouts[0]['scout_id']} and parsed 1 initial news article(s).")


async def test_create_detects_existing_scout(tmp_db, tavily):
    engine = _engine()
    await engine.create("acme")
    assert (await engine.create("acme")).startswith("Scout already exists for Acme Corp")


async def test_unresolved_subjects_do_not_block_each_other(tmp_db, tavily):
    """Fixed bug: two unresolved subjects (id None) used to count as duplicates."""
    await _engine(resolver=FakeResolver(None, "Unknown A")).create("a")
    msg = await _engine(resolver=FakeResolver(None, "Unknown B")).create("b")
    assert msg.startswith("Successfully created")
    assert "(ticker: N/A)" in msg


async def test_failed_first_sync_still_creates_scout(tmp_db, tavily):
    msg = await _engine(source=FakeSource(RuntimeError("boom"))).create("a")
    assert msg.endswith(" (failed to run initial sync).")
    assert len(scout_repository().list_scouts()) == 1


async def test_sync_counts_only_new_items(tmp_db, tavily):
    engine = _engine()
    await engine.create("a")  # stores T1
    engine.extractor = FakeExtractor([{"title": "T1"}, {"title": "T2", "content": "x"}])
    assert await engine.sync_all() == "Synced 1 scout(s). Discovered and stored 1 new articles in database."


async def test_sync_skips_scouts_whose_source_failed(tmp_db, tavily):
    engine = _engine()
    await engine.create("a")
    engine.source = FakeSource(report=None)
    assert await engine.sync_all() == "Synced 0 scout(s). Discovered and stored 0 new articles in database."


async def test_sync_without_scouts(tmp_db):
    assert await _engine().sync_all() == "No scouts registered to sync."


async def test_ingest_for_unknown_scout_returns_none(tmp_db):
    assert await _engine().ingest_for_scout_id("nope", "report") is None


async def test_news_and_list_text(tmp_db, tavily):
    engine = _engine()
    await engine.create("a")
    assert "Acme Corp (ticker: ACME)" in engine.list_text()
    assert engine.news_text("acme").startswith("News & Updates for Acme Corp:")
    assert "[1] T1" in engine.news_text("acme corp")
    assert engine.news_text("zzz").startswith("No news found")


def test_strip_code_fence():
    assert _strip_code_fence("```json\n[1]\n```") == "[1]"
    assert _strip_code_fence("[1]") == "[1]"


async def test_extractor_ignores_empty_report():
    assert await LLMItemExtractor("{report}", function_name="x").extract("  ") == []


async def test_first_sync_message_counts_parsed_items(tmp_db, tavily):
    """As before the refactor: 'parsed N' counts what the report yielded,
    even items already stored (duplicates are still not stored twice)."""
    engine = _engine(extractor=FakeExtractor([{"title": "T1"}, {"title": "T1"}, {"title": "T2"}]))
    msg = await engine.create("a")
    assert "parsed 3 initial news article(s)" in msg
    assert len(scout_repository().list_items()) == 2


@pytest.mark.parametrize("base_url,expected_model", [
    ("http://tensorzero.test/openai/v1", "tensorzero::function_name::test_scout_web_agent"),
    ("https://openrouter.ai/api/v1", "test-model"),  # a raw provider gets LLM_MODEL, not a TensorZero id
])
async def test_hermes_source_resolves_model_like_other_agents(monkeypatch, base_url, expected_model):
    import sys
    import types

    from src.core.scout.adapters import HermesReportSource

    seen = {}

    class FakeAIAgent:
        def __init__(self, **kwargs):
            seen.update(kwargs)

        def chat(self, prompt):
            seen["prompt"] = prompt
            return "report"

    monkeypatch.setenv("LLM_BASE_URL", base_url)
    monkeypatch.setitem(sys.modules, "run_agent", types.SimpleNamespace(AIAgent=FakeAIAgent))
    source = HermesReportSource("Look up {name}: {query}", function_name="test_scout_web_agent")
    assert await source.fetch_report("Acme Corp", "news") == "report"
    assert seen["model"] == expected_model
    assert seen["base_url"] == base_url
    assert seen["prompt"] == "Look up Acme Corp: news"


def test_adapters_require_an_explicit_function_name():
    from src.core.scout.adapters import HermesReportSource, LLMItemExtractor

    for cls in (HermesReportSource, LLMItemExtractor):
        with pytest.raises(TypeError):
            cls("prompt")
