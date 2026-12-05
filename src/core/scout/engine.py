"""The scout workflow, independent of any domain."""

import logging
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Callable, Optional, Protocol

from src.core.scout.repository import ScoutRepository, scout_repository
from src.core.settings import get_settings

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Subject:
    id: Optional[str]   # canonical id if one could be resolved (e.g. a ticker or catalogue id)
    name: str           # display name


class SubjectResolver(Protocol):
    async def resolve(self, name: str) -> Subject:
        ...


class ReportSource(Protocol):
    async def fetch_report(self, subject_name: str, query: str) -> Optional[str]:
        ...


class ItemExtractor(Protocol):
    async def extract(self, report: str) -> list[dict]:
        ...


@dataclass(frozen=True)
class ScoutTexts:
    """Domain wording. `{name}` is the subject's display name."""

    subject_label: str = "subject"   # e.g. "company"
    id_label: str = "ID"             # e.g. "ticker"
    default_query: str = "Monitor the latest news and updates about '{name}'."
    news_header: str = "News & Updates for {name}:"
    news_empty: str = ("No news found in the database for '{query}'. "
                       "Call 'create_scout' to register a monitor for it.")


def _today() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


class ScoutEngine:
    def __init__(
        self,
        resolver: SubjectResolver,
        source: ReportSource,
        extractor: ItemExtractor,
        texts: ScoutTexts = ScoutTexts(),
        repository: Callable[[], ScoutRepository] = scout_repository,
    ):
        self.resolver = resolver
        self.source = source
        self.extractor = extractor
        self.texts = texts
        self._repository = repository  # resolved per call: follows the active database

    @property
    def repo(self) -> ScoutRepository:
        return self._repository()

    # -- workflow -----------------------------------------------------------

    async def create(self, name: str, query: Optional[str] = None) -> str:
        if not get_settings().tavily_api_key:
            return ("Error: TAVILY_API_KEY is not set in the environment variables. "
                    "Local scouting requires Tavily search.")

        subject = await self.resolver.resolve(name)
        for scout in self.repo.list_scouts():
            same_id = subject.id is not None and scout["subject_id"] == subject.id
            if same_id or scout["subject_name"] == subject.name:
                return f"Scout already exists for {subject.name} (Scout ID: {scout['scout_id']})"

        query = query or self.texts.default_query.format(name=subject.name)
        scout_id = f"local-scout-{uuid.uuid4().hex[:8]}"
        self.repo.create_scout(scout_id, subject.id, subject.name, query)
        logger.info("Created scout '%s' for %s", scout_id, subject.name)

        # Immediate first sync so the user gets results right away.
        try:
            parsed, _added = await self._sync_scout(self.repo.get_scout(scout_id))
            sync_msg = f" and parsed {parsed} initial news article(s)" if parsed > 0 else ""
        except Exception as exc:
            logger.error("Failed to perform initial sync for scout %s: %s", scout_id, exc)
            sync_msg = " (failed to run initial sync)"

        t = self.texts
        return (f"Successfully created Hermes news scout for {t.subject_label} '{subject.name}' "
                f"({t.id_label}: {subject.id or 'N/A'}) with ID {scout_id}{sync_msg}.")

    async def sync_all(self) -> str:
        scouts = self.repo.list_scouts()
        if not scouts:
            return "No scouts registered to sync."
        synced = new_items = 0
        for scout in scouts:
            try:
                report = await self.source.fetch_report(scout["subject_name"], scout["query"])
                if report is None:
                    continue
                synced += 1
                new_items += (await self._ingest(scout, report))[1]
            except Exception as exc:
                logger.error("Failed to sync scout %s: %s", scout["scout_id"], exc)
        return f"Synced {synced} scout(s). Discovered and stored {new_items} new articles in database."

    async def ingest(self, scout: dict, report: str) -> int:
        """Extract items from `report` and store the new ones. Returns how many were new."""
        return (await self._ingest(scout, report))[1]

    async def _ingest(self, scout: dict, report: str) -> tuple[int, int]:
        """(items parsed from the report, items newly stored)."""
        if not report or not report.strip():
            return 0, 0
        items = await self.extractor.extract(report)
        added = 0
        for item in items:
            if self.repo.add_item(
                subject_id=scout["subject_id"],
                subject_name=scout["subject_name"],
                title=item.get("title", "Update"),
                content=item.get("content", ""),
                published_at=item.get("published_at") or _today(),
                source_url=item.get("source_url"),
            ):
                added += 1
        return len(items), added

    async def ingest_for_scout_id(self, scout_id: str, report: str) -> Optional[int]:
        """Webhook entry point; None if the scout is unknown."""
        scout = self.repo.get_scout(scout_id)
        if not scout:
            logger.error("Received report for unregistered scout %s", scout_id)
            return None
        return await self.ingest(scout, report)

    async def _sync_scout(self, scout: dict) -> tuple[int, int]:
        report = await self.source.fetch_report(scout["subject_name"], scout["query"])
        return await self._ingest(scout, report) if report else (0, 0)

    # -- read-only views (returned to the LLM as tool results) ---------------

    def list_text(self) -> str:
        scouts = self.repo.list_scouts()
        if not scouts:
            return "No active Hermes monitoring scouts registered."
        lines = ["Registered Web Monitoring Scouts:"]
        for idx, s in enumerate(scouts, 1):
            lines.append(f"{idx}. {s['subject_name']} ({self.texts.id_label}: {s['subject_id'] or 'N/A'})")
            lines.append(f"   - Scout ID: {s['scout_id']}")
            lines.append(f"   - Monitor Query: {s['query']}")
            lines.append(f"   - Status: {s['status']}")
            lines.append(f"   - Created At: {s['created_at']}")
        return "\n".join(lines)

    def news_text(self, name_or_id: str) -> str:
        query = name_or_id.strip().lower()
        matches = [
            item for item in self.repo.list_items()
            if (item["subject_id"] and query == item["subject_id"].lower()) or query in item["subject_name"].lower()
        ]
        if not matches:
            return self.texts.news_empty.format(query=name_or_id)
        lines = [self.texts.news_header.format(name=matches[0]["subject_name"])]
        for idx, item in enumerate(matches, 1):
            lines.append(f"\n[{idx}] {item['title']}")
            lines.append(f"Published: {item['published_at']}")
            if item["source_url"]:
                lines.append(f"Source: {item['source_url']}")
            lines.append(f"Content: {item['content']}")
        return "\n".join(lines)
