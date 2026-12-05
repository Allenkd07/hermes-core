"""A domain's selectable tools, loaded from its registry JSON."""

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ToolInfo:
    name: str
    description: str  # enriched_description when present, else description
    sample_questions: tuple[str, ...] = ()

    @property
    def router_line(self) -> str:
        return f"- {self.name}: {self.description.replace(chr(10), ' ').strip()}"

    @property
    def embedding_text(self) -> str:
        samples = "\n".join(self.sample_questions)
        return f"Tool Name: {self.name}\nDescription: {self.description}\nExamples:\n{samples}"


def load_catalog(path: Path, excluded: Iterable[str] = ()) -> Optional[list[ToolInfo]]:
    """Tools from `path`, minus `excluded`; None if the registry is unusable."""
    if not path.exists():
        logger.warning("[ToolSelector] Registry not found at %s", path)
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.error("[ToolSelector] Failed to load registry %s: %s", path, exc)
        return None
    excluded = set(excluded)
    return [
        ToolInfo(
            name=t["name"],
            description=t.get("enriched_description", t.get("description", "")),
            sample_questions=tuple(t.get("sample_questions", [])),
        )
        for t in raw
        if t["name"] not in excluded
    ]
