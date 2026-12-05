"""
Tool selection engine (src/core/tools), exercised with a synthetic travel
registry and rules. Network-backed parts are replaced by fakes.
"""

import json

import pytest

from src.core.tools.catalog import ToolInfo, load_catalog
from src.core.tools.embedding_index import EmbeddingIndex
from src.core.tools.rules import GroupRule, ReplaceRule, RequiresRule, apply_rules
from src.core.tools.selector import ToolSelector, selector_for
from src.core.tools.strategies import (
    EmbeddingStrategy, LLMRouterStrategy, build_router_prompt, cosine_similarity,
)

from src.core.tools.rules import GroupRule, ReplaceRule, RequiresRule  # noqa: E402
from src.core.tools.selector import ToolSelectionSpec  # noqa: E402

TOOLS = ["search_places", "search_places_db", "legacy_search", "compare_hotels", "compare_flights",
         "get_hotel_details", "get_hotel_reviews", "plan_trip", "get_weather"]
EXCLUDED = frozenset({"legacy_search"})
RULES = (
    ReplaceRule(old="search_places_db", new="search_places"),
    GroupRule(tools=("compare_hotels", "compare_flights")),
    RequiresRule(when=frozenset({"get_hotel_details", "get_hotel_reviews", "compare_hotels"}), add=("search_places",)),
    RequiresRule(when=frozenset({"plan_trip"}), add=("get_hotel_details", "get_weather")),
)


@pytest.fixture(scope="session")
def SPEC(tmp_path_factory):
    folder = tmp_path_factory.mktemp("travel_tools")
    registry = folder / "registry.json"
    registry.write_text(json.dumps([{"name": t, "description": f"{t} tool", "sample_questions": [f"use {t}"]}
                                    for t in TOOLS]), encoding="utf-8")
    return ToolSelectionSpec(registry_path=registry, embeddings_path=folder / "embeddings.json",
                             subject="travel", routing_rules="Prefer search_places over search_places_db.",
                             excluded=EXCLUDED, rules=RULES)


class FakeStrategy:
    def __init__(self, name):
        self.name = name
        self.picks: list[str] = []
        self.offered: set[str] = set()

    def select(self, prompt, tools):
        self.offered = {t.name for t in tools}
        return list(self.picks)


@pytest.fixture
def selector(SPEC):
    llm, emb = FakeStrategy("llm"), FakeStrategy("embedding")
    return ToolSelector(SPEC, strategies=[llm, emb]), llm, emb


def test_empty_prompt_returns_none(selector):
    assert selector[0].select("") is None


def test_no_tools_from_either_strategy_returns_none(selector):
    assert selector[0].select("hello") is None


def test_union_keeps_strategy_order_without_duplicates(selector):
    sel, llm, emb = selector
    llm.picks = ["get_weather"]
    emb.picks = ["search_places", "get_weather"]
    assert sel.select("q") == ["get_weather", "search_places"]


def test_excluded_tools_are_never_offered(selector):
    sel, llm, emb = selector
    sel.select("q")
    assert llm.offered and "legacy_search" not in llm.offered and emb.offered == llm.offered


def test_replace_rule(selector):
    sel, llm, _ = selector
    llm.picks = ["search_places_db"]
    assert sel.select("q") == ["search_places"]


def test_group_rule_brings_its_partner_and_requirements(selector):
    sel, llm, _ = selector
    llm.picks = ["compare_hotels"]
    assert set(sel.select("q")) == {"compare_hotels", "compare_flights", "search_places"}


def test_requirements_chain_to_a_fixpoint(selector):
    """plan_trip needs get_hotel_details, which itself needs search_places."""
    sel, llm, _ = selector
    llm.picks = ["plan_trip"]
    assert set(sel.select("q")) == {"plan_trip", "get_hotel_details", "get_weather", "search_places"}


ROUTER_PROMPT_TRAVEL = (
    "You are a precise travel tool selection router. Your job is to "
    "select the most relevant tools for a user query from the list of "
    "available tools.\n"
    "You must analyze the user query and output ONLY a raw JSON array of "
    "strings containing the exact matching names of the selected tools.\n"
    "Do not include any explanation, conversational filler, introductory "
    "remarks, or concluding remarks.\n"
    "Do not use markdown code block formatting (like ```json ... ```). "
    "Just return the raw JSON array string.\n"
    "Only select the tools that are strictly necessary to answer the user "
    "query. Typically, select 1 to 4 tools. If no tools are relevant, "
    "return an empty array [].\n\n"
    "IMPORTANT: Keep your internal reasoning/thoughts extremely concise (maximum 1-2 sentences). "
    "Do not write long step-by-step analyses in your thoughts.\n\n"
    "Prefer search_places over search_places_db.\n\n"
    "Available Tools:\n- a: first line\n- b: second"
)


def test_router_prompt_is_pinned(SPEC):
    tools = [ToolInfo("a", "first\nline"), ToolInfo("b", " second ")]
    assert build_router_prompt(SPEC.subject, SPEC.routing_rules, tools) == ROUTER_PROMPT_TRAVEL


def test_router_prompt_without_rules_has_no_empty_block():
    prompt = build_router_prompt("travel", "", [ToolInfo("a", "d")])
    assert "thoughts.\n\nAvailable Tools:\n- a: d" in prompt


def test_every_pack_registry_matches_its_embeddings():
    """For each pack with tool selection: the registry loads, and every stored
    vector belongs to a known tool (missing vectors only warn at runtime)."""
    from src.core.domain import available_domains, load_domain

    for name in available_domains():
        spec = load_domain(name).tools
        if spec is None:
            continue
        tools = load_catalog(spec.registry_path, spec.excluded)
        assert tools, f"{name}: empty or unreadable registry {spec.registry_path}"
        if spec.embeddings_path.exists():
            vectors = json.loads(spec.embeddings_path.read_text(encoding="utf-8"))
            assert set(vectors) <= {t.name for t in tools} | set(spec.excluded), f"{name}: orphan vectors"


def test_missing_registry_means_no_filter(SPEC, tmp_path):
    from dataclasses import replace

    spec = replace(SPEC, registry_path=tmp_path / "missing.json")
    llm = FakeStrategy("llm")
    llm.picks = ["x"]
    assert ToolSelector(spec, strategies=[llm]).select("q") is None


def test_selectors_are_cached_per_spec(SPEC):
    assert selector_for(SPEC) is selector_for(SPEC)


def test_catalog_is_read_once(selector, monkeypatch):
    import src.core.tools.selector as selector_mod

    sel, llm, _ = selector
    calls = []
    real = selector_mod.load_catalog
    monkeypatch.setattr(selector_mod, "load_catalog", lambda *a: calls.append(1) or real(*a))
    llm.picks = ["get_weather"]
    sel.select("a")
    sel.select("b")
    assert calls == [1]


# ---------------------------------------------------------------------------
# Rules
# ---------------------------------------------------------------------------

def test_rules_run_to_a_fixpoint_regardless_of_order():
    rules = [RequiresRule(when=frozenset({"b"}), add=("c",)), RequiresRule(when=frozenset({"a"}), add=("b",))]
    assert apply_rules(["a"], rules) == ["a", "b", "c"]


def test_rules_that_never_settle_raise():
    class EverGrowing:
        def apply(self, selected):
            return selected + [f"t{len(selected)}"]

    with pytest.raises(RuntimeError, match="did not settle"):
        apply_rules(["a"], [EverGrowing()])


def test_group_rule_only_fires_when_a_member_is_selected():
    assert GroupRule(("x", "y")).apply(["z"]) == ["z"]
    assert GroupRule(("x", "y")).apply(["y"]) == ["y", "x"]


# ---------------------------------------------------------------------------
# Strategies
# ---------------------------------------------------------------------------

class _Resp:
    def __init__(self, content):
        self._content = content

    def raise_for_status(self):
        pass

    def json(self):
        return {"choices": [{"message": {"content": self._content}}]}


def test_llm_router_parses_fenced_json_and_drops_unknown_names(monkeypatch):
    monkeypatch.setenv("ROUTER_LLM_API_KEY", "k")
    sent = {}

    def post(url, **kw):
        sent.update(kw["json"])
        return _Resp('```json\n["get_weather", "made_up"]\n```')

    strategy = LLMRouterStrategy("travel", post=post)
    assert strategy.select("q", [ToolInfo("get_weather", "d")]) == ["get_weather"]
    assert sent["temperature"] == 0.0 and sent["chat_template_kwargs"] == {"enable_thinking": False}


def test_llm_router_falls_back_to_name_matching(monkeypatch):
    monkeypatch.setenv("ROUTER_LLM_API_KEY", "k")
    strategy = LLMRouterStrategy("x", post=lambda url, **kw: _Resp("use get_weather please"))
    assert strategy.select("q", [ToolInfo("get_weather", "d"), ToolInfo("other", "d")]) == ["get_weather"]


def test_llm_router_without_key_is_skipped(monkeypatch):
    for var in ("ROUTER_LLM_API_KEY", "TOOL_LLM_API_KEY", "LLM_API_KEY"):
        monkeypatch.setenv(var, "")

    def boom(*a, **kw):
        raise AssertionError("must not call the router without a key")

    assert LLMRouterStrategy("x", post=boom).select("q", [ToolInfo("a", "d")]) == []


class FakeEmbedder:
    def __init__(self, available=True, vector=(1.0, 0.0)):
        self.available = available
        self.vector = list(vector)
        self.texts: list[str] = []

    def embed(self, text):
        self.texts.append(text)
        return list(self.vector) if self.available else None


class FakeIndex:
    def __init__(self, vectors):
        self.vectors = vectors

    def vectors_for(self, tools):
        return {t.name: self.vectors[t.name] for t in tools if t.name in self.vectors}


def test_embedding_ranking_uses_cosine_similarity():
    tools = [ToolInfo(n, "d") for n in "abc"]
    strategy = EmbeddingStrategy(FakeIndex({"a": [1.0, 0.0], "b": [0.0, 1.0], "c": [0.7, 0.7]}),
                                 FakeEmbedder(), top_k=2)
    assert strategy.select("q", tools) == ["a", "c"]


def test_embedding_failure_returns_nothing():
    strategy = EmbeddingStrategy(FakeIndex({"a": [1.0]}), FakeEmbedder(available=False))
    assert strategy.select("q", [ToolInfo("a", "d")]) == []


def test_cosine_similarity_edge_cases():
    assert cosine_similarity([1, 0], [1, 0]) == pytest.approx(1.0)
    assert cosine_similarity([1, 0], [0, 1]) == pytest.approx(0.0)
    assert cosine_similarity([0, 0], [1, 1]) == 0.0


# ---------------------------------------------------------------------------
# Embedding index (read-only at runtime) and the offline builder
# ---------------------------------------------------------------------------

from src.core.tools.embedding_index import build_embeddings, text_hash  # noqa: E402


def _write(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")


def test_index_reads_vectors_and_never_writes(tmp_path):
    path = tmp_path / "emb.json"
    _write(path, {"a": [1.0]})
    before = path.read_text()
    index = EmbeddingIndex(path, configured_model=lambda: "m1")
    assert index.vectors_for([ToolInfo("a", "d"), ToolInfo("b", "d")]) == {"a": [1.0]}
    assert path.read_text() == before and not index.meta_path.exists()


def test_index_loads_once(tmp_path, monkeypatch):
    import src.core.tools.embedding_index as ei

    path = tmp_path / "emb.json"
    _write(path, {"a": [1.0]})
    reads = []
    real = ei._read_json
    monkeypatch.setattr(ei, "_read_json", lambda p: reads.append(p) or real(p))
    index = EmbeddingIndex(path, configured_model=lambda: "m1")
    index.vectors_for([ToolInfo("a", "d")])
    index.vectors_for([ToolInfo("a", "d")])
    assert len(reads) == 2  # vectors + meta, once


def test_missing_file_is_retried_later(tmp_path):
    path = tmp_path / "emb.json"
    index = EmbeddingIndex(path, configured_model=lambda: "m1")
    assert index.vectors_for([ToolInfo("a", "d")]) == {}
    _write(path, {"a": [1.0]})
    assert index.vectors_for([ToolInfo("a", "d")]) == {"a": [1.0]}


def test_model_mismatch_disables_embedding_selection(tmp_path, caplog):
    path = tmp_path / "emb.json"
    _write(path, {"a": [1.0]})
    _write(tmp_path / "emb.meta.json", {"model": "old-model", "hashes": {}})
    index = EmbeddingIndex(path, configured_model=lambda: "new-model")
    assert index.vectors_for([ToolInfo("a", "d")]) == {}
    assert "embedding selection is off" in caplog.text


def test_stale_tools_are_reported(tmp_path, caplog):
    path = tmp_path / "emb.json"
    _write(path, {"a": [1.0]})
    _write(tmp_path / "emb.meta.json", {"model": "m1", "hashes": {"a": "outdated"}})
    EmbeddingIndex(path, configured_model=lambda: "m1").vectors_for([ToolInfo("a", "d"), ToolInfo("b", "d")])
    assert "['a', 'b']" in caplog.text


class _BuildEmbedder(FakeEmbedder):
    def __init__(self, model="m1", **kw):
        super().__init__(**kw)
        self.model = model


def test_builder_embeds_missing_and_stale_only(tmp_path):
    path = tmp_path / "emb.json"
    a, b = ToolInfo("a", "same"), ToolInfo("b", "new")
    _write(path, {"a": [0.5], "gone": [0.1]})
    _write(tmp_path / "emb.meta.json", {"model": "m1", "hashes": {"a": text_hash(a.embedding_text)}})
    embedder = _BuildEmbedder()
    summary = build_embeddings([a, b], path, embedder)
    assert summary == {"embedded": 1, "failed": [], "total": 2}
    assert json.loads(path.read_text()) == {"a": [0.5], "b": [1.0, 0.0]}  # removed tool dropped
    meta = json.loads((tmp_path / "emb.meta.json").read_text())
    assert meta["model"] == "m1" and set(meta["hashes"]) == {"a", "b"}


def test_builder_refuses_unverified_vectors_without_flag(tmp_path):
    path = tmp_path / "emb.json"
    _write(path, {"a": [0.5]})
    with pytest.raises(RuntimeError, match="model is unknown"):
        build_embeddings([ToolInfo("a", "d"), ToolInfo("b", "d")], path, _BuildEmbedder())
    summary = build_embeddings([ToolInfo("a", "d"), ToolInfo("b", "d")], path, _BuildEmbedder(), trust_existing=True)
    assert summary["embedded"] == 1


def test_builder_rebuilds_everything_when_the_model_changed(tmp_path):
    path = tmp_path / "emb.json"
    _write(path, {"a": [0.5]})
    _write(tmp_path / "emb.meta.json", {"model": "old", "hashes": {}})
    embedder = _BuildEmbedder(model="new")
    assert build_embeddings([ToolInfo("a", "d")], path, embedder)["embedded"] == 1
    assert json.loads(path.read_text()) == {"a": [1.0, 0.0]}


def test_builder_writes_nothing_if_a_full_rebuild_fails(tmp_path):
    path = tmp_path / "emb.json"
    _write(path, {"a": [0.5]})
    _write(tmp_path / "emb.meta.json", {"model": "old", "hashes": {}})

    class Flaky(_BuildEmbedder):
        def embed(self, text):
            return None

    with pytest.raises(RuntimeError, match="nothing written"):
        build_embeddings([ToolInfo("a", "d")], path, Flaky(model="new"))
    assert json.loads(path.read_text()) == {"a": [0.5]}


# ---------------------------------------------------------------------------
# Selector robustness
# ---------------------------------------------------------------------------

def test_failed_catalog_load_is_retried(SPEC, tmp_path):
    from dataclasses import replace

    registry = tmp_path / "registry.json"
    spec = replace(SPEC, registry_path=registry)
    llm = FakeStrategy("llm")
    llm.picks = ["x"]
    selector = ToolSelector(spec, strategies=[llm])
    assert selector.select("q") is None
    _write(registry, [{"name": "x", "description": "d"}])
    assert selector.select("q") == ["x"]


def test_rules_that_never_settle_fall_back_to_no_filter(SPEC):
    from dataclasses import replace

    class EverGrowing:
        def apply(self, selected):
            return selected + [f"t{len(selected)}"]

    spec = replace(SPEC, rules=(EverGrowing(),))
    llm = FakeStrategy("llm")
    llm.picks = ["get_weather"]
    assert ToolSelector(spec, strategies=[llm]).select("q") is None


def test_selector_cache_accepts_unhashable_rules(SPEC):
    from dataclasses import dataclass, replace

    @dataclass  # not frozen: unhashable
    class Custom:
        def apply(self, selected):
            return selected

    spec = replace(SPEC, rules=(Custom(),))
    assert selector_for(spec) is selector_for(spec)
