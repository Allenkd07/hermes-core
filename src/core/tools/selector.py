"""
ToolSelector: runs the strategies, unions their picks, applies the rules.

A domain opts in by putting a `ToolSelectionSpec` in its manifest. Selectors
are cached per spec object (lazy singleton), so the registry and the embedding
file are read once per process instead of on every chat request.

Selection never breaks a chat turn: whenever it cannot produce a filtered list
it returns None, which means "give the agents all their tools".
"""

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from src.core.tools.catalog import ToolInfo, load_catalog
from src.core.tools.embedding_index import Embedder, EmbeddingIndex
from src.core.tools.rules import Rule, apply_rules
from src.core.tools.strategies import EmbeddingStrategy, LLMRouterStrategy, SelectionStrategy

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ToolSelectionSpec:
    registry_path: Path
    embeddings_path: Path
    subject: str                      # e.g. "travel", used in the router prompt
    routing_rules: str = ""           # extra router-prompt guidance
    excluded: frozenset[str] = frozenset()
    rules: tuple[Rule, ...] = field(default=())
    top_k: int = 3


class ToolSelector:
    def __init__(self, spec: ToolSelectionSpec, strategies: Optional[list[SelectionStrategy]] = None):
        self.spec = spec
        self._catalog: Optional[list[ToolInfo]] = None
        if strategies is None:
            strategies = [
                LLMRouterStrategy(spec.subject, spec.routing_rules),
                EmbeddingStrategy(EmbeddingIndex(spec.embeddings_path), Embedder(), spec.top_k),
            ]
        self.strategies = strategies

    @property
    def catalog(self) -> Optional[list[ToolInfo]]:
        if self._catalog is None:  # a failed load is retried on the next request
            self._catalog = load_catalog(self.spec.registry_path, self.spec.excluded)
        return self._catalog

    def select(self, prompt: str) -> Optional[list[str]]:
        """Tool names for `prompt`, or None meaning "no filter, give agents everything"."""
        if not prompt or not self.catalog:
            return None
        combined: list[str] = []
        for strategy in self.strategies:
            picks = strategy.select(prompt, self.catalog)
            logger.info("[ToolSelector] %s selected tools: %s", strategy.name, picks)
            combined += [t for t in picks if t not in combined]
        if not combined:
            logger.warning("[ToolSelector] No strategy returned tools. Returning None (no filter).")
            return None
        try:
            final = apply_rules(combined, self.spec.rules)
        except Exception:
            logger.exception("[ToolSelector] Rules failed for %s. Returning None (no filter).", combined)
            return None
        logger.info("[ToolSelector] Final tools: %s", final)
        return final


# Keyed by object identity: specs are module-level constants, and identity does
# not require every rule to be hashable. The spec is kept alongside so its id
# cannot be reused while cached.
_selectors: dict[int, tuple[ToolSelectionSpec, ToolSelector]] = {}


def selector_for(spec: ToolSelectionSpec) -> ToolSelector:
    entry = _selectors.get(id(spec))
    if entry is None:
        entry = _selectors[id(spec)] = (spec, ToolSelector(spec))
    return entry[1]


def reset_selectors() -> None:
    _selectors.clear()
