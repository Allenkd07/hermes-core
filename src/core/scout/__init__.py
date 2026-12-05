"""
Scouts: watch a subject on the web and keep what is found.

A scout is registered for a *subject* (a company, a product, a topic...), runs a
web-research agent for it on demand or on a schedule, extracts structured items
from the report and stores them. Domains plug in the domain-specific parts:

- SubjectResolver  turns a user-given name into a canonical (id, name)  [Strategy]
- ReportSource     produces a raw report for a scout (HermesReportSource
                   adapts NousResearch's hermes-agent)                    [Adapter]
- ItemExtractor    turns a report into items (LLMItemExtractor)
- ScoutTexts       the domain's wording for prompts and tool replies
"""

from src.core.scout.engine import (
    ItemExtractor, ReportSource, ScoutEngine, ScoutTexts, Subject, SubjectResolver,
)
from src.core.scout.repository import DEFAULT_SCHEMA, ScoutRepository, ScoutSchema, scout_repository

__all__ = [
    "ItemExtractor", "ReportSource", "ScoutEngine", "ScoutTexts", "Subject", "SubjectResolver",
    "DEFAULT_SCHEMA", "ScoutRepository", "ScoutSchema", "scout_repository",
]
