"""
Centralized LLM model builder with API key rotation.

Set LLM_API_KEY to a comma-separated list of keys to enable fallback:
  LLM_API_KEY=sk-key1,sk-key2,sk-key3

On a rate-limit error the rotator advances to the next key; the caller
must rebuild the runner and retry (see stream_team_run).
"""

import os
import logging

from agno.models.openai import OpenAIChat
from agno.models.groq import Groq

logger = logging.getLogger(__name__)


class _KeyRotator:
    def __init__(self):
        raw = os.getenv("LLM_API_KEY", "")
        self._keys = [k.strip() for k in raw.split(",") if k.strip()]
        self._index = 0

    def current(self) -> str:
        return self._keys[self._index] if self._keys else ""

    def rotate(self) -> bool:
        """Advance to next key. Returns False if all keys are exhausted."""
        if len(self._keys) <= 1:
            return False
        next_idx = (self._index + 1) % len(self._keys)
        if next_idx <= self._index:
            return False
        self._index = next_idx
        logger.warning("Rate limit hit — rotated to API key index %d/%d", self._index + 1, len(self._keys))
        return True

    def reset(self):
        self._index = 0


_rotator = _KeyRotator()


def build_model(function_name: str | None = None):
    """Build an LLM model instance using the current active API key.

    If function_name is provided and LLM_BASE_URL points to TensorZero,
    the model id becomes tensorzero::function_name::<function_name>.
    """
    model_id = os.getenv("LLM_MODEL", "llama-3.3-70b-versatile")
    api_key = _rotator.current()
    base_url = os.getenv("LLM_BASE_URL")

    is_tensorzero = "tensorzero" in (base_url or "").lower()
    if is_tensorzero and function_name:
        model_id = f"tensorzero::function_name::{function_name}"

    is_groq = "groq" in (base_url or "").lower() or "groq" in (model_id or "").lower()

    if is_groq and base_url:
        base_url = base_url.rstrip("/")
        if base_url.endswith("/openai/v1"):
            base_url = base_url[:-10]
        elif base_url.endswith("/v1"):
            base_url = base_url[:-3]
    return OpenAIChat(id=model_id, api_key=api_key, base_url=base_url)


def rotate_key() -> bool:
    """Rotate to the next API key. Returns True if a new key is available."""
    return _rotator.rotate()
