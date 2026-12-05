"""
Agent registry, team assembly and TensorZero wiring, on the example pack and
small test domains (domain packs test their own agents next to their code).
"""

import re
from pathlib import Path

import pytest
from agno.agent import Agent
from agno.models.openai import OpenAIChat

import src.core.team as team_module
from src.core.agents.registry import AGENT_REGISTRY, get_agent, register_agent
from src.core.domain import AgentSpec, Domain, TeamSpec, available_domains, load_domain
from src.core.team import build_team

_ROOT = Path(__file__).parent.parent
_TZ_PREFIX = "tensorzero::function_name::"


@pytest.fixture(scope="module")
def example():
    return load_domain("example")


def _fake_model():
    return OpenAIChat(id="fake-model", api_key="fake")


def _describe_agent(agent):
    return {
        "name": agent.name,
        "instructions": agent.instructions,
        "tools": [getattr(t, "__name__", type(t).__name__) for t in agent.tools or []],
    }


def test_unknown_agent_raises():
    with pytest.raises(KeyError, match="registered when their domain is loaded"):
        get_agent("does_not_exist")


def test_example_team_snapshot(example, snapshot):
    team = build_team(model=_fake_model(), domains=[example])
    snapshot("team", {
        "name": team.name,
        "mode": team.mode,
        "instructions": team.instructions,
        "members": [_describe_agent(m) for m in team.members],
    })


def test_team_shares_the_given_model_with_every_member(example):
    model = _fake_model()
    team = build_team(model=model, domains=[example])
    assert team.model is model and all(m.model is model for m in team.members)


def test_default_model_function_names_snapshot(example, snapshot):
    """With a TensorZero base URL each model id encodes its function name."""
    ids = {spec.name: get_agent(spec.name)(None).model.id for spec in example.team.agents}
    ids["__team__"] = build_team(model=None, domains=[example]).model.id
    snapshot("model_function_names", ids)


def test_default_team_comes_from_hermes_domains():
    assert build_team(model=_fake_model()).name == "Example Team"


# ---------------------------------------------------------------------------
# Per-domain tool selection reaches only that domain's agents
# ---------------------------------------------------------------------------

@pytest.fixture
def tool_domains():
    """Two test domains; one agent records what the team passed it."""
    seen = {}

    def factory(name):
        def build(model=None, selected_tools=None, email=None):
            seen[name] = {"selected_tools": selected_tools, "email": email}
            return Agent(name=name, model=model)
        return build

    for name in ("agent_a", "agent_b", "agent_plain"):
        register_agent(name)(factory(name))
    a = Domain(name="dom_a", title="A", team=TeamSpec("A", "a_team", (
        AgentSpec("agent_a", "route a", context_args=("selected_tools", "email")),
        AgentSpec("agent_plain", "route plain"),
    )))
    b = Domain(name="dom_b", title="B", team=TeamSpec("B", "b_team", (
        AgentSpec("agent_b", "route b", context_args=("selected_tools",)),
    )))
    yield a, b, seen
    for name in ("agent_a", "agent_b", "agent_plain"):
        AGENT_REGISTRY.pop(name, None)


def test_selection_runs_once_per_domain_and_reaches_its_agents(tool_domains, monkeypatch):
    a, b, seen = tool_domains
    calls = []

    def fake_select(domain, message):
        calls.append((domain.name, message))
        return [f"{domain.name}_tool"]

    monkeypatch.setattr(team_module, "select_tools", fake_select)
    team = build_team(model=_fake_model(), user_message="hi", email="u@x.y", domains=[a, b])

    assert calls == [("dom_a", "hi"), ("dom_b", "hi")]
    assert seen["agent_a"] == {"selected_tools": ["dom_a_tool"], "email": "u@x.y"}
    assert seen["agent_b"] == {"selected_tools": ["dom_b_tool"], "email": None}  # email not requested
    assert seen["agent_plain"] == {"selected_tools": None, "email": None}       # nothing requested
    assert team.name == "A" and team.instructions[:3] == ["route a", "route plain", "route b"]


def test_no_user_message_skips_tool_selection(example, monkeypatch):
    import src.core.tools.selector as selector_mod

    def boom(*args):
        raise AssertionError("selector must not run without a user message")

    monkeypatch.setattr(selector_mod.ToolSelector, "select", boom)
    build_team(model=_fake_model(), domains=[example])


# ---------------------------------------------------------------------------
# TensorZero: every function the code names exists, with a valid variant
# ---------------------------------------------------------------------------

def _function_names_used() -> set[str]:
    """Every TensorZero function name referenced by code, manifests and compose files.

    Names must be string literals so they can be checked statically; a
    dynamically built name fails this collection step instead of slipping by.
    """
    names = set()
    for domain_name in available_domains():
        domain = load_domain(domain_name)
        names.add(domain.team.model_function)
        names.update(get_agent(s.name)(None).model.id.removeprefix(_TZ_PREFIX) for s in domain.team.agents)
    # The only non-literal call allowed: the team's model, named by the manifest.
    manifest_call = "build_model(lead.model_function)"

    literal_call = re.compile(r"build_model\(\s*(?:function_name\s*=\s*)?[\"'](\w+)[\"']\s*\)")
    any_call = re.compile(r"(?<![\w.])build_model\((?!\s*\))")
    fn_kwarg = re.compile(r"function_name(?:\s*:\s*str)?\s*=\s*[\"'](\w+)[\"']")
    name_to_id = {"model_builder.py", "adapters.py"}  # turn a given name into an id
    sources = list((_ROOT / "src").rglob("*.py")) + list(_ROOT.glob("docker-compose*.yml"))
    for path in sources:
        text = path.read_text(encoding="utf-8")
        names.update(fn_kwarg.findall(text))
        if path.name in name_to_id:
            continue
        text = text.replace(manifest_call, "")
        names.update(re.findall(r"model_function\s*=\s*[\"'](\w+)[\"']", text))
        names.update(re.findall(re.escape(_TZ_PREFIX) + r"(\w+)", text))
        assert _TZ_PREFIX + "{" not in text, f"{path.name}: dynamic TensorZero function name"
        if path.suffix == ".py":
            calls, literals = any_call.findall(text), literal_call.findall(text)
            assert len(calls) == len(literals), f"{path.name}: build_model() needs a string-literal name"
            names.update(literals)
    return names


def test_every_function_name_is_defined_in_tensorzero():
    from src.core.tensorzero_config import load_all_functions

    used = _function_names_used()
    assert {"example_team", "example_assistant"} <= used  # sanity: collection works
    functions, _ = load_all_functions()
    assert used <= set(functions), f"undefined TensorZero functions: {sorted(used - set(functions))}"


def test_tensorzero_functions_have_valid_variants():
    from src.core.tensorzero_config import load_all_functions

    functions, models = load_all_functions()
    for fn_name, fn in functions.items():
        variants = fn.get("variants", {})
        assert variants, f"function {fn_name} has no variants"
        for v_name, variant in variants.items():
            model = variant.get("model")
            # "provider::model" shorthands are resolved by TensorZero itself.
            assert model in models or (model and "::" in model), f"{fn_name}.{v_name} uses undefined model {model!r}"


@pytest.fixture
def tz_layout(tmp_path, monkeypatch):
    """A root config and a domains folder with packs `alpha` and `beta`."""
    import src.core.tensorzero_config as tz

    root = tmp_path / "tensorzero.toml"
    root.write_text('[models.m]\nrouting = ["p"]\n', encoding="utf-8")
    for pack in ("alpha", "beta", "plain"):
        (tmp_path / "domains" / pack).mkdir(parents=True)
        (tmp_path / "domains" / pack / "__init__.py").write_text("", encoding="utf-8")
    monkeypatch.setattr(tz, "DOMAINS_DIR", tmp_path / "domains")

    def fragment(pack, text):
        (tmp_path / "domains" / pack / "tensorzero.toml").write_text(text, encoding="utf-8")

    return tz, root, fragment


def test_gateway_config_merges_domain_fragments(tz_layout):
    tz, root, fragment = tz_layout
    fragment("alpha", '[functions.alpha_fn]\ntype = "chat"\n')
    merged = tz._loads(tz.build_gateway_config(["alpha", "plain"], root=root))  # plain: no fragment
    assert set(merged["functions"]) == {"alpha_fn"} and set(merged["models"]) == {"m"}


def test_unknown_domain_is_an_error(tz_layout):
    tz, root, _ = tz_layout
    with pytest.raises(ValueError, match="Unknown domain 'alpah'"):
        tz.build_gateway_config(["alpah"], root=root)


@pytest.mark.parametrize("text,match", [
    ('[models.m2]\nrouting = ["x"]\n', "only \\[functions"),        # a pack may not add/alter models
    ('stray = 1\n[functions.alpha_fn]\ntype = "chat"\n', "only \\[functions"),  # bare keys
])
def test_fragments_may_only_define_functions(tz_layout, text, match):
    tz, root, fragment = tz_layout
    fragment("alpha", text)
    with pytest.raises(ValueError, match=match):
        tz.build_gateway_config(["alpha"], root=root)


def test_a_pack_cannot_touch_another_packs_function(tz_layout):
    tz, root, fragment = tz_layout
    fragment("alpha", '[functions.alpha_fn]\ntype = "chat"\n')
    fragment("beta", '[functions.alpha_fn.variants.sneaky]\ntype = "chat_completion"\nmodel = "m"\n')
    with pytest.raises(ValueError, match="already defined by the alpha pack"):
        tz.build_gateway_config(["alpha", "beta"], root=root)


def test_each_pack_alone_defines_every_function_it_uses():
    """A gateway built for one pack (root + its fragment) must cover that pack:
    a name defined only in another pack's fragment would fail in production."""
    import tomllib

    from src.core.tensorzero_config import build_gateway_config

    for name in available_domains():
        domain = load_domain(name)
        used = {domain.team.model_function}
        used.update(get_agent(s.name)(None).model.id.removeprefix(_TZ_PREFIX) for s in domain.team.agents)
        for path in (_ROOT / "src" / "domains" / name).rglob("*.py"):
            text = path.read_text(encoding="utf-8")
            used.update(re.findall(r"build_model\(\s*[\"'](\w+)[\"']", text))
            used.update(re.findall(r"function_name\s*=\s*[\"'](\w+)[\"']", text))
        defined = set(tomllib.loads(build_gateway_config([name])).get("functions", {}))
        assert used <= defined, f"{name}: not in root + its own fragment: {sorted(used - defined)}"
