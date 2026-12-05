"""
Domain-neutral settings, read from the environment.

Domain packs keep their own settings in their package.
`get_settings()` is a lazy, resettable singleton: the environment is read on
first use rather than at import time, and tests can `reset_settings()`.
"""

import os
from dataclasses import dataclass
from typing import Optional

from dotenv import load_dotenv

load_dotenv()


def _env(*names: str, default: str = "") -> str:
    """First non-empty value among `names`."""
    for name in names:
        value = os.getenv(name)
        if value:
            return value
    return default


@dataclass(frozen=True)
class CoreSettings:
    llm_api_key: str
    llm_model: str
    llm_base_url: str

    embedding_api_key: str
    embedding_base_url: str
    embedding_model: str

    # Tool-selection router LLM: ROUTER_LLM_* > TOOL_LLM_* > LLM_*. It calls the
    # provider directly, bypassing the TensorZero URL docker-compose puts in LLM_BASE_URL.
    router_api_key: str
    router_base_url: str
    router_model: str

    tavily_api_key: str

    @classmethod
    def from_env(cls) -> "CoreSettings":
        llm_api_key = _env("LLM_API_KEY")
        llm_model = _env("LLM_MODEL", default="llama-3.3-70b-versatile")
        llm_base_url = _env("LLM_BASE_URL", default="https://openrouter.ai/api/v1")
        return cls(
            llm_api_key=llm_api_key,
            llm_model=llm_model,
            llm_base_url=llm_base_url,
            embedding_api_key=_env("EMBEDDING_API_KEY"),
            embedding_base_url=_env("EMBEDDING_BASE_URL", default="https://openrouter.ai/api/v1"),
            embedding_model=_env("EMBEDDING_MODEL", default="nvidia/llama-nemotron-embed-vl-1b-v2:free"),
            router_api_key=_env("ROUTER_LLM_API_KEY", "TOOL_LLM_API_KEY", default=llm_api_key),
            router_base_url=_env("ROUTER_LLM_BASE_URL", "TOOL_LLM_BASE_URL", default=llm_base_url),
            router_model=_env("ROUTER_LLM_MODEL", "TOOL_LLM_MODEL", default=llm_model),
            tavily_api_key=_env("TAVILY_API_KEY"),
        )


_settings: Optional[CoreSettings] = None


def get_settings() -> CoreSettings:
    global _settings
    if _settings is None:
        _settings = CoreSettings.from_env()
    return _settings


def reset_settings() -> None:
    global _settings
    _settings = None
