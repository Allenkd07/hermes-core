"""The shared SQLite database file and its connections."""

import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterator, Optional, Sequence

from src.core.paths import REPO_ROOT

_DEFAULT_PATH = REPO_ROOT / "chat_sessions.db"


def _utc_now_iso() -> str:
    # Naive ISO-8601 UTC, the format already stored in existing databases.
    return datetime.now(timezone.utc).replace(tzinfo=None).isoformat()


class Database:
    def __init__(self, path: Path, clock: Callable[[], str] = _utc_now_iso):
        self.path = str(path)
        self.clock = clock  # injectable so tests get deterministic timestamps
        self._schemas: set[str] = set()

    def now(self) -> str:
        return self.clock()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        """A connection that commits on success, rolls back on error, always closes."""
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA journal_mode = WAL")
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def ensure_schema(self, owner: str, statements: Sequence[str]) -> None:
        """Run `owner`'s CREATE statements once per Database instance."""
        if owner in self._schemas:
            return
        with self.connect() as conn:
            for statement in statements:
                conn.execute(statement)
        self._schemas.add(owner)


_database: Optional[Database] = None


def get_database() -> Database:
    """The process-wide database: CHAT_DB_PATH, else <repo>/chat_sessions.db."""
    global _database
    if _database is None:
        _database = Database(Path(os.getenv("CHAT_DB_PATH") or _DEFAULT_PATH))
    return _database


def set_database(database: Database) -> None:
    global _database
    _database = database


def reset_database() -> None:
    global _database
    _database = None
