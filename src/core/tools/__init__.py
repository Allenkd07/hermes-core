"""
Hybrid tool selection: an LLM router and embedding similarity each propose
tools, their union is post-processed by a domain's declarative rules.

- catalog.py          the domain's tool list (registry JSON)
- embedding_index.py  tool embeddings, loaded once and refreshed when stale
- strategies.py       LLMRouterStrategy, EmbeddingStrategy (Strategy pattern)
- rules.py            ReplaceRule, GroupRule, RequiresRule (rule pipeline)
- selector.py         ToolSelectionSpec (in a Domain manifest) + ToolSelector
"""

from src.core.tools.rules import GroupRule, ReplaceRule, RequiresRule
from src.core.tools.selector import ToolSelectionSpec, ToolSelector, reset_selectors, selector_for

__all__ = [
    "GroupRule", "ReplaceRule", "RequiresRule",
    "ToolSelectionSpec", "ToolSelector", "reset_selectors", "selector_for",
]
