"""
Post-selection rules (a rule pipeline), declared as data by each domain.

Rules are applied repeatedly until nothing changes, so their order does not
matter: a tool added by one rule can trigger another (e.g. a dependency that
itself needs a lookup tool).
"""

from dataclasses import dataclass
from typing import Iterable, Protocol


class Rule(Protocol):
    def apply(self, selected: list[str]) -> list[str]:
        ...


def _add_missing(selected: list[str], tools: Iterable[str]) -> list[str]:
    return selected + [t for t in tools if t not in selected]


@dataclass(frozen=True)
class ReplaceRule:
    """Never use `old`; use `new` instead."""
    old: str
    new: str

    def apply(self, selected: list[str]) -> list[str]:
        if self.old not in selected:
            return selected
        return _add_missing([t for t in selected if t != self.old], [self.new])


@dataclass(frozen=True)
class GroupRule:
    """Tools that only make sense together: one selected brings all."""
    tools: tuple[str, ...]

    def apply(self, selected: list[str]) -> list[str]:
        if not any(t in selected for t in self.tools):
            return selected
        return _add_missing(selected, self.tools)


@dataclass(frozen=True)
class RequiresRule:
    """If any of `when` is selected, `add` must be selected too."""
    when: frozenset[str]
    add: tuple[str, ...]

    def apply(self, selected: list[str]) -> list[str]:
        if not any(t in self.when for t in selected):
            return selected
        return _add_missing(selected, self.add)


def apply_rules(selected: list[str], rules: Iterable[Rule], max_rounds: int = 10) -> list[str]:
    rules = list(rules)
    for _ in range(max_rounds):
        before = list(selected)
        for rule in rules:
            selected = rule.apply(selected)
        if selected == before:
            return selected
    raise RuntimeError(f"Tool rules did not settle after {max_rounds} rounds: {selected}")
