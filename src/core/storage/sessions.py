"""Chat sessions and their messages."""

from typing import Optional

from src.core.storage.database import Database, get_database

SCHEMA = (
    """CREATE TABLE IF NOT EXISTS sessions (
        id         TEXT PRIMARY KEY,
        title      TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        created_at TEXT NOT NULL
    )""",
    """CREATE TABLE IF NOT EXISTS messages (
        id         INTEGER PRIMARY KEY AUTOINCREMENT,
        session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
        role       TEXT NOT NULL,
        content    TEXT NOT NULL,
        created_at TEXT NOT NULL
    )""",
)


class SessionRepository:
    def __init__(self, db: Database):
        self.db = db
        db.ensure_schema("core.sessions", SCHEMA)

    def upsert_session(self, session_id: str, title: str) -> dict:
        now = self.db.now()
        with self.db.connect() as conn:
            conn.execute(
                "INSERT OR IGNORE INTO sessions (id, title, updated_at, created_at) VALUES (?, ?, ?, ?)",
                (session_id, title, now, now),
            )
        return {"id": session_id, "title": title, "updatedAt": now}

    def list_sessions(self) -> list:
        with self.db.connect() as conn:
            rows = conn.execute("SELECT id, title, updated_at FROM sessions ORDER BY updated_at DESC").fetchall()
        return [{"id": r["id"], "title": r["title"], "updatedAt": r["updated_at"]} for r in rows]

    def get_messages(self, session_id: str) -> list:
        with self.db.connect() as conn:
            rows = conn.execute(
                "SELECT role, content FROM messages WHERE session_id=? ORDER BY id", (session_id,)
            ).fetchall()
        return [{"role": r["role"], "content": r["content"]} for r in rows]

    def add_message(self, session_id: str, role: str, content: str) -> None:
        now = self.db.now()
        with self.db.connect() as conn:
            conn.execute(
                "INSERT INTO messages (session_id, role, content, created_at) VALUES (?, ?, ?, ?)",
                (session_id, role, content, now),
            )
            conn.execute("UPDATE sessions SET updated_at=? WHERE id=?", (now, session_id))

    def delete_last_assistant(self, session_id: str) -> None:
        with self.db.connect() as conn:
            row = conn.execute(
                "SELECT id, role FROM messages WHERE session_id=? ORDER BY id DESC LIMIT 1", (session_id,)
            ).fetchone()
            if row and row["role"] == "assistant":
                conn.execute("DELETE FROM messages WHERE id=?", (row["id"],))

    def delete_session(self, session_id: str) -> None:
        with self.db.connect() as conn:
            conn.execute("DELETE FROM sessions WHERE id=?", (session_id,))

    def get_recent_for_llm(self, session_id: str, n: int = 6) -> list:
        with self.db.connect() as conn:
            rows = conn.execute(
                "SELECT role, content FROM messages WHERE session_id=? ORDER BY id DESC LIMIT ?", (session_id, n)
            ).fetchall()
        return [{"role": r["role"], "content": r["content"]} for r in reversed(rows)]


def session_repository(db: Optional[Database] = None) -> SessionRepository:
    return SessionRepository(db or get_database())
