"""
Tool embeddings: read-only at runtime, (re)built offline.

Files, next to each other:
  <name>.json        {tool_name: vector}
  <name>.meta.json   {"model": <embedding model>, "hashes": {tool_name: sha256 of embedded text}}

At runtime the index only READS them (once per process, never on the request
path's critical section beyond that first read), so a chat request never waits
on embedding calls and nothing is written into the source tree. It reports
problems instead of fixing them:
  - tools with no vector, or whose text changed since they were embedded
    -> warning; those tools can still be chosen by the LLM router
  - vectors made with a different EMBEDDING_MODEL than the one configured
    -> error, and the embedding strategy is disabled: comparing vectors from
       two models would rank tools at random
Without a meta file (older checkouts) the vectors are trusted as-is.

`build_embeddings()` (used by scripts/refresh_tool_embeddings.py) embeds what
is missing or stale and writes both files.
"""

import hashlib
import json
import logging
from pathlib import Path
from typing import Callable, Optional

import requests

from src.core.settings import get_settings
from src.core.tools.catalog import ToolInfo

logger = logging.getLogger(__name__)


class Embedder:
    """OpenAI-compatible /embeddings client using the core settings."""

    def __init__(self, post: Callable = requests.post):
        self._post = post

    @property
    def available(self) -> bool:
        return bool(get_settings().embedding_api_key)

    @property
    def model(self) -> str:
        return get_settings().embedding_model

    def embed(self, text: str) -> Optional[list[float]]:
        s = get_settings()
        if not s.embedding_api_key:
            logger.warning("[ToolSelector] EMBEDDING_API_KEY not configured.")
            return None
        try:
            resp = self._post(
                f"{s.embedding_base_url.rstrip('/')}/embeddings",
                headers={"Authorization": f"Bearer {s.embedding_api_key}", "Content-Type": "application/json"},
                json={"model": s.embedding_model, "input": text},
                timeout=15,
            )
            resp.raise_for_status()
            return resp.json()["data"][0]["embedding"]
        except Exception as exc:
            logger.error("[ToolSelector] Embedding API call failed: %s", exc)
            return None


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def meta_path_for(path: Path) -> Path:
    return path.with_name(path.stem + ".meta.json")


def _read_json(path: Path) -> Optional[dict]:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.error("[ToolSelector] Failed to load %s: %s", path, exc)
        return None


def stale_tools(tools: list[ToolInfo], vectors: dict, meta: Optional[dict]) -> list[ToolInfo]:
    """Tools with no vector, or whose text changed since their recorded hash."""
    hashes = (meta or {}).get("hashes", {})
    return [
        t for t in tools
        if t.name not in vectors or (t.name in hashes and hashes[t.name] != text_hash(t.embedding_text))
    ]


class EmbeddingIndex:
    def __init__(self, path: Path, configured_model: Callable[[], str] = lambda: get_settings().embedding_model):
        self.path = path
        self.meta_path = meta_path_for(path)
        self._configured_model = configured_model
        self._vectors: Optional[dict[str, list[float]]] = None

    def vectors_for(self, tools: list[ToolInfo]) -> dict[str, list[float]]:
        """Vectors for `tools`; empty if the file is unusable or from another model."""
        if self._vectors is None:
            loaded = self._load(tools)
            if loaded is None:
                return {}  # not cached: a file that appears later is picked up
            self._vectors = loaded
        return {t.name: self._vectors[t.name] for t in tools if t.name in self._vectors}

    def _load(self, tools: list[ToolInfo]) -> Optional[dict]:
        vectors = _read_json(self.path)
        if vectors is None:
            logger.error("[ToolSelector] No usable embeddings at %s; embedding selection is off. "
                         "Run scripts/refresh_tool_embeddings.py.", self.path)
            return None
        meta = _read_json(self.meta_path)
        model = (meta or {}).get("model")
        if model and model != self._configured_model():
            logger.error("[ToolSelector] %s was built with %r but EMBEDDING_MODEL is %r; embedding selection "
                         "is off. Run scripts/refresh_tool_embeddings.py.", self.path.name, model,
                         self._configured_model())
            return {}
        stale = stale_tools(tools, vectors, meta)
        if stale:
            logger.warning("[ToolSelector] %d tool(s) have no up-to-date embedding and can only be chosen by "
                           "the LLM router: %s. Run scripts/refresh_tool_embeddings.py.",
                           len(stale), [t.name for t in stale])
        return vectors


def build_embeddings(tools: list[ToolInfo], path: Path, embedder: Embedder,
                     rebuild_all: bool = False, trust_existing: bool = False) -> dict:
    """Embed missing/stale tools (or all) and write vectors + meta. Returns a summary.

    Existing vectors without a meta file come from an unknown model; adding new
    ones next to them could mix models, so that needs `rebuild_all` or an
    explicit `trust_existing`.
    """
    if not embedder.available:
        raise RuntimeError("EMBEDDING_API_KEY is not set")
    vectors = _read_json(path) or {}
    meta = _read_json(meta_path_for(path)) or {}
    if vectors and not meta and not (rebuild_all or trust_existing):
        raise RuntimeError("Existing vectors have no meta file, so their model is unknown. "
                           "Use --all to rebuild, or --trust-existing if they match EMBEDDING_MODEL.")
    model_changed = meta.get("model") not in (None, embedder.model)
    todo = tools if (rebuild_all or model_changed) else stale_tools(tools, vectors, meta)

    hashes = dict(meta.get("hashes", {}))
    failed = []
    for tool in todo:
        vector = embedder.embed(tool.embedding_text)
        if vector:
            vectors[tool.name] = vector
            hashes[tool.name] = text_hash(tool.embedding_text)
        else:
            failed.append(tool.name)
    if failed and (rebuild_all or model_changed):
        raise RuntimeError(f"Could not embed {failed}; nothing written (would mix models)")

    names = {t.name for t in tools}
    vectors = {n: v for n, v in vectors.items() if n in names}  # drop removed tools
    for tool in tools:  # trusted pre-meta vectors get their hash recorded
        if tool.name in vectors:
            hashes.setdefault(tool.name, text_hash(tool.embedding_text))
    hashes = {n: h for n, h in hashes.items() if n in vectors}

    path.write_text(json.dumps(vectors, indent=2), encoding="utf-8")
    meta_path_for(path).write_text(
        json.dumps({"model": embedder.model, "hashes": hashes}, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {"embedded": len(todo) - len(failed), "failed": failed, "total": len(vectors)}
