"""
SQLite storage: one database file, tables owned by repositories.

Patterns, and why:
- Repository: each owner (core sessions, core scouts, a domain's alerts) keeps
  its own tables and queries, instead of one class mixing them all.
- Lazy, resettable singleton for the Database: every repository shares one
  file; tests swap it with `set_database`.
"""

from src.core.storage.database import Database, get_database, reset_database, set_database
from src.core.storage.sessions import SessionRepository, session_repository

__all__ = [
    "Database", "get_database", "reset_database", "set_database",
    "SessionRepository", "session_repository",
]
