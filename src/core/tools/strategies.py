"""
Selection strategies (Strategy pattern): each proposes tool names for a prompt.

Two exist because they fail differently: the LLM router understands intent but
can miss tools, embedding similarity is cheap and recall-oriented. The selector
takes their union; a domain could run either one alone.
"""

import json
import logging
import math
import re
from typing import Callable, Protocol

import requests

from src.core.settings import get_settings
from src.core.tools.catalog import ToolInfo
from src.core.tools.embedding_index import Embedder, EmbeddingIndex

logger = logging.getLogger(__name__)


class SelectionStrategy(Protocol):
    name: str

    def select(self, prompt: str, tools: list[ToolInfo]) -> list[str]:
        ...


# ---------------------------------------------------------------------------
# LLM router
# ---------------------------------------------------------------------------

def build_router_prompt(subject: str, routing_rules: str, tools: list[ToolInfo]) -> str:
    """System prompt for the router LLM. `subject` names the domain
    (e.g. "travel"); `routing_rules` is the domain's extra guidance."""
    head = (
        f"You are a precise {subject} tool selection router. Your job is to "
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
    )
    rules = f"{routing_rules}\n\n" if routing_rules else ""
    tool_lines = "\n".join(t.router_line for t in tools)
    return f"{head}{rules}Available Tools:\n{tool_lines}"


class LLMRouterStrategy:
    name = "llm"

    def __init__(self, subject: str, routing_rules: str = "", post: Callable = requests.post):
        self.subject = subject
        self.routing_rules = routing_rules
        self._post = post

    def select(self, prompt: str, tools: list[ToolInfo]) -> list[str]:
        s = get_settings()
        if not s.router_api_key:
            logger.warning("[ToolSelector] No ROUTER_LLM_API_KEY configured — skipping LLM selection")
            return []
        valid = {t.name for t in tools}
        content = ""
        try:
            resp = self._post(
                f"{s.router_base_url.rstrip('/')}/chat/completions",
                headers={"Authorization": f"Bearer {s.router_api_key}", "Content-Type": "application/json"},
                json={
                    "model": s.router_model,
                    "messages": [
                        {"role": "system", "content": build_router_prompt(self.subject, self.routing_rules, tools)},
                        {"role": "user", "content": f"User Query: {prompt}"},
                    ],
                    "temperature": 0.0,
                    "max_tokens": 2048,
                    "reasoning_budget": 0,
                    "chat_template_kwargs": {"enable_thinking": False},
                },
                timeout=15,
            )
            resp.raise_for_status()
            raw = resp.json()["choices"][0]["message"].get("content")
            if not raw:
                logger.warning("[ToolSelector] LLM returned null/empty content — skipping LLM selection")
                return []
            content = raw.strip()
            fence = re.search(r"```(?:json)?\s*(.*?)\s*```", content, re.DOTALL)
            parsed = json.loads(fence.group(1).strip() if fence else content)
            if isinstance(parsed, list):
                return [t for t in parsed if isinstance(t, str) and t in valid]
        except json.JSONDecodeError:
            logger.warning("[ToolSelector] JSON decode failed — falling back to name matching")
            return [t.name for t in tools if t.name in content]
        except Exception as exc:
            logger.error("[ToolSelector] LLM call failed: %s", exc)
        return []


# ---------------------------------------------------------------------------
# Embedding similarity
# ---------------------------------------------------------------------------

def cosine_similarity(v1: list[float], v2: list[float]) -> float:
    dot = sum(a * b for a, b in zip(v1, v2))
    norm_a = math.sqrt(sum(a * a for a in v1))
    norm_b = math.sqrt(sum(b * b for b in v2))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


class EmbeddingStrategy:
    name = "embedding"

    def __init__(self, index: EmbeddingIndex, embedder: Embedder, top_k: int = 3):
        self.index = index
        self.embedder = embedder
        self.top_k = top_k

    def select(self, prompt: str, tools: list[ToolInfo]) -> list[str]:
        vectors = self.index.vectors_for(tools)
        if not vectors:
            return []
        query = self.embedder.embed(prompt)
        if not query:
            return []
        ranked = sorted(vectors, key=lambda name: cosine_similarity(query, vectors[name]), reverse=True)
        return ranked[: self.top_k]
