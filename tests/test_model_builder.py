"""Model builder: TensorZero function routing and API-key rotation."""

import src.utils.model_builder as mb


def test_tensorzero_function_name_in_model_id(monkeypatch):
    monkeypatch.setenv("LLM_BASE_URL", "http://tensorzero.test/openai/v1")
    assert mb.build_model("my_fn").id == "tensorzero::function_name::my_fn"
    assert mb.build_model().id == "test-model"


def test_non_tensorzero_keeps_model_id(monkeypatch):
    monkeypatch.setenv("LLM_BASE_URL", "https://openrouter.ai/api/v1")
    assert mb.build_model("my_fn").id == "test-model"


def test_key_rotation_walks_keys_once(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "k1, k2 ,k3")
    rot = mb._KeyRotator()
    assert rot.current() == "k1"
    assert rot.rotate() and rot.current() == "k2"
    assert rot.rotate() and rot.current() == "k3"
    assert rot.rotate() is False and rot.current() == "k3"  # exhausted: no wrap-around
    rot.reset()
    assert rot.current() == "k1"


def test_single_key_never_rotates(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "only")
    assert mb._KeyRotator().rotate() is False
