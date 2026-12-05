"""
Scouts and the items (news, updates) they collect.

Rows always come back with neutral keys:
  scout: scout_id, subject_id, subject_name, query, status, created_at
  item:  id, subject_id, subject_name, title, content, published_at, source_url, created_at

The physical table/column names come from a `ScoutSchema`, so a domain whose
database predates this module can keep its own names (it passes its schema;
everyone else uses the neutral default).
"""

from dataclasses import dataclass
from typing import Optional

from src.core.storage.database import Database, get_database

# Columns every scout/item table has; subject columns may not reuse these names.
_FIXED_COLUMNS = frozenset({"scout_id", "query", "status", "created_at", "id", "title", "content",
                            "published_at", "source_url"})


@dataclass(frozen=True)
class ScoutSchema:
    scouts_table: str = "scouts"
    items_table: str = "scout_items"
    subject_id_column: str = "subject_id"
    subject_name_column: str = "subject_name"

    def __post_init__(self):
        names = (self.scouts_table, self.items_table, self.subject_id_column, self.subject_name_column)
        for value in names:
            if not value.isidentifier():  # interpolated into SQL (quoted, but keep them plain)
                raise ValueError(f"Invalid SQL identifier in ScoutSchema: {value!r}")
        if self.scouts_table.casefold() == self.items_table.casefold():
            raise ValueError("ScoutSchema: scouts_table and items_table must differ")
        columns = (self.subject_id_column.casefold(), self.subject_name_column.casefold())
        if columns[0] == columns[1] or set(columns) & _FIXED_COLUMNS:
            raise ValueError(f"ScoutSchema: subject columns must be distinct and not one of {sorted(_FIXED_COLUMNS)}")

    @property
    def key(self) -> str:
        return ":".join(("scouts", self.scouts_table, self.items_table, self.subject_id_column, self.subject_name_column))

    def q(self, name: str) -> str:
        """Quoted identifier (safe even for SQL keywords such as "order")."""
        return f'"{name}"'

    def ddl(self) -> tuple[str, ...]:
        sid, sname = self.q(self.subject_id_column), self.q(self.subject_name_column)
        return (
            f"""CREATE TABLE IF NOT EXISTS {self.q(self.scouts_table)} (
                scout_id      TEXT PRIMARY KEY,
                {sid}         TEXT,
                {sname}       TEXT NOT NULL,
                query         TEXT NOT NULL,
                status        TEXT NOT NULL,
                created_at    TEXT NOT NULL
            )""",
            f"""CREATE TABLE IF NOT EXISTS {self.q(self.items_table)} (
                id            INTEGER PRIMARY KEY AUTOINCREMENT,
                {sid}         TEXT,
                {sname}       TEXT NOT NULL,
                title         TEXT NOT NULL,
                content       TEXT NOT NULL,
                published_at  TEXT NOT NULL,
                source_url    TEXT,
                created_at    TEXT NOT NULL
            )""",
        )

    @property
    def scout_select(self) -> str:
        return (f"scout_id, {self.q(self.subject_id_column)} AS subject_id, "
                f"{self.q(self.subject_name_column)} AS subject_name, query, status, created_at")

    @property
    def item_select(self) -> str:
        return (f"id, {self.q(self.subject_id_column)} AS subject_id, "
                f"{self.q(self.subject_name_column)} AS subject_name, "
                "title, content, published_at, source_url, created_at")

    @property
    def scouts(self) -> str:
        return self.q(self.scouts_table)

    @property
    def items(self) -> str:
        return self.q(self.items_table)

    @property
    def sid(self) -> str:
        return self.q(self.subject_id_column)

    @property
    def sname(self) -> str:
        return self.q(self.subject_name_column)


DEFAULT_SCHEMA = ScoutSchema()


class ScoutRepository:
    def __init__(self, db: Database, schema: ScoutSchema = DEFAULT_SCHEMA):
        self.db = db
        self.schema = schema
        db.ensure_schema(schema.key, schema.ddl())

    # -- scouts -------------------------------------------------------------

    def create_scout(self, scout_id: str, subject_id: Optional[str], subject_name: str, query: str) -> None:
        s = self.schema
        with self.db.connect() as conn:
            conn.execute(
                f"INSERT OR REPLACE INTO {s.scouts} (scout_id, {s.sid}, {s.sname}, query, status, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (scout_id, subject_id, subject_name, query, "active", self.db.now()),
            )

    def list_scouts(self) -> list:
        s = self.schema
        with self.db.connect() as conn:
            rows = conn.execute(f"SELECT {s.scout_select} FROM {s.scouts} ORDER BY created_at DESC").fetchall()
        return [dict(r) for r in rows]

    def get_scout(self, scout_id: str) -> Optional[dict]:
        s = self.schema
        with self.db.connect() as conn:
            row = conn.execute(f"SELECT {s.scout_select} FROM {s.scouts} WHERE scout_id=?", (scout_id,)).fetchone()
        return dict(row) if row else None

    def update_scout_status(self, scout_id: str, status: str) -> None:
        with self.db.connect() as conn:
            conn.execute(f"UPDATE {self.schema.scouts} SET status=? WHERE scout_id=?", (status, scout_id))

    # -- collected items ----------------------------------------------------

    def add_item(self, subject_id: Optional[str], subject_name: str, title: str, content: str,
                 published_at: str, source_url: Optional[str]) -> bool:
        """Store an item unless one with the same subject name and title exists.
        Returns True when a new row was written."""
        s = self.schema
        with self.db.connect() as conn:
            # One statement, so the duplicate check and the insert cannot interleave.
            cursor = conn.execute(
                f"INSERT INTO {s.items} ({s.sid}, {s.sname}, title, content, published_at, source_url, created_at) "
                f"SELECT ?, ?, ?, ?, ?, ?, ? WHERE NOT EXISTS "
                f"(SELECT 1 FROM {s.items} WHERE {s.sname}=? AND title=?)",
                (subject_id, subject_name, title, content, published_at, source_url, self.db.now(),
                 subject_name, title),
            )
            return cursor.rowcount == 1

    def list_items(self, subject_id: Optional[str] = None) -> list:
        s = self.schema
        with self.db.connect() as conn:
            if subject_id:
                rows = conn.execute(
                    f"SELECT {s.item_select} FROM {s.items} WHERE {s.sid}=? ORDER BY published_at DESC", (subject_id,)
                ).fetchall()
            else:
                rows = conn.execute(f"SELECT {s.item_select} FROM {s.items} ORDER BY published_at DESC").fetchall()
        return [dict(r) for r in rows]


def scout_repository(db: Optional[Database] = None, schema: ScoutSchema = DEFAULT_SCHEMA) -> ScoutRepository:
    return ScoutRepository(db or get_database(), schema)
