"""Repositories on the shared SQLite database. Table names must not change."""

import itertools
import sqlite3
from datetime import datetime, timedelta

import pytest

from src.core.scout import ScoutSchema, scout_repository
from src.core.storage import Database, get_database, session_repository


@pytest.fixture
def ticking_db(tmp_db):
    """Deterministic, strictly increasing timestamps."""
    ticks = itertools.count()
    tmp_db.clock = lambda: (datetime(2026, 1, 1) + timedelta(seconds=next(ticks))).isoformat()
    return tmp_db


def test_schema_table_names(tmp_db, snapshot):
    session_repository(), scout_repository()
    with sqlite3.connect(tmp_db.path) as conn:
        tables = sorted(r[0] for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
        ))
    snapshot("db_tables", tables)


def test_repositories_use_the_installed_database(tmp_db):
    assert get_database() is tmp_db
    assert session_repository().db is tmp_db


def test_schema_is_created_once_per_database(tmp_db, monkeypatch):
    calls = []
    real = Database.connect
    monkeypatch.setattr(Database, "connect", lambda self: calls.append(1) or real(self))
    session_repository()
    first = len(calls)
    session_repository()
    assert len(calls) == first  # second construction runs no DDL


def test_connections_are_closed(tmp_db):
    with tmp_db.connect() as conn:
        pass
    with pytest.raises(sqlite3.ProgrammingError):
        conn.execute("SELECT 1")


def test_failed_write_rolls_back(tmp_db):
    repo = session_repository()
    with pytest.raises(RuntimeError):
        with tmp_db.connect() as conn:
            conn.execute("INSERT INTO sessions VALUES ('x', 't', 'u', 'c')")
            raise RuntimeError("boom")
    assert repo.list_sessions() == []


# ---------------------------------------------------------------------------
# Sessions (core)
# ---------------------------------------------------------------------------

def test_sessions_and_messages(tmp_store):
    s = tmp_store.upsert_session("s1", "First")
    assert s["id"] == "s1" and s["title"] == "First"
    tmp_store.upsert_session("s1", "Ignored")  # INSERT OR IGNORE keeps the first title
    assert [x["title"] for x in tmp_store.list_sessions()] == ["First"]

    for i in range(8):
        tmp_store.add_message("s1", "user" if i % 2 == 0 else "assistant", f"m{i}")
    recent = tmp_store.get_recent_for_llm("s1")
    assert [m["content"] for m in recent] == ["m2", "m3", "m4", "m5", "m6", "m7"]

    tmp_store.delete_last_assistant("s1")
    assert tmp_store.get_messages("s1")[-1]["content"] == "m6"
    tmp_store.delete_last_assistant("s1")  # last is now a user message: no-op
    assert tmp_store.get_messages("s1")[-1]["content"] == "m6"


def test_delete_session_cascades_messages(tmp_store):
    tmp_store.upsert_session("s1", "t")
    tmp_store.add_message("s1", "user", "x")
    tmp_store.delete_session("s1")
    assert tmp_store.list_sessions() == []
    assert tmp_store.get_messages("s1") == []


def test_sessions_ordered_by_most_recent_activity(ticking_db):
    repo = session_repository()
    repo.upsert_session("old", "a")
    repo.upsert_session("new", "b")
    repo.add_message("old", "user", "bump")
    assert [s["id"] for s in repo.list_sessions()] == ["old", "new"]


def test_timestamps_keep_the_stored_format(tmp_store):
    stamp = tmp_store.upsert_session("s", "t")["updatedAt"]
    parsed = datetime.fromisoformat(stamp)
    assert parsed.tzinfo is None  # naive UTC, as in existing databases


# ---------------------------------------------------------------------------
# Scouts (core)
# ---------------------------------------------------------------------------

def test_scouts(tmp_db):
    repo = scout_repository()
    repo.create_scout("sc1", "ACME", "Acme Corp", "news")
    assert repo.get_scout("sc1")["status"] == "active"
    repo.update_scout_status("sc1", "paused")
    assert repo.get_scout("sc1")["status"] == "paused"
    assert [s["scout_id"] for s in repo.list_scouts()] == ["sc1"]
    assert repo.get_scout("missing") is None


def test_items_dedup_and_filter(tmp_db):
    repo = scout_repository()
    assert repo.add_item("ACME", "Acme Corp", "T1", "c", "2026-01-02", None) is True
    assert repo.add_item("ACME", "Acme Corp", "T1", "dup", "2026-01-03", None) is False
    assert repo.add_item("GLOBEX", "Globex", "T2", "c", "2026-01-01", "http://x") is True
    items = repo.list_items()
    assert len(items) == 2
    assert set(items[0]) == {"id", "subject_id", "subject_name", "title", "content", "published_at",
                             "source_url", "created_at"}
    assert [n["title"] for n in repo.list_items("GLOBEX")] == ["T2"]


def test_custom_schema_keeps_neutral_keys(tmp_db):
    """A domain with older table names passes its own schema; rows still use neutral keys."""
    schema = ScoutSchema(scouts_table="watchers", items_table="findings",
                         subject_id_column="code", subject_name_column="label")
    repo = scout_repository(schema=schema)
    repo.create_scout("w1", "C1", "Thing", "q")
    repo.add_item("C1", "Thing", "T", "c", "2026-01-01", None)
    assert repo.get_scout("w1")["subject_name"] == "Thing"
    assert repo.list_items("C1")[0]["subject_id"] == "C1"
    with sqlite3.connect(tmp_db.path) as conn:
        cols = [r[1] for r in conn.execute("PRAGMA table_info(findings)")]
    assert "code" in cols and "label" in cols


@pytest.mark.parametrize("bad", ["scouts; DROP TABLE x", "a b", ""])
def test_schema_rejects_non_identifiers(bad):
    with pytest.raises(ValueError):
        ScoutSchema(scouts_table=bad)


@pytest.mark.parametrize("kwargs", [
    {"subject_id_column": "title"},                                   # reuses a fixed column
    {"subject_name_column": "ID"},                                    # case-insensitive clash
    {"subject_id_column": "code", "subject_name_column": "CODE"},     # same column twice
    {"scouts_table": "same", "items_table": "SAME"},                  # same table twice
])
def test_schema_rejects_clashing_names(kwargs):
    with pytest.raises(ValueError):
        ScoutSchema(**kwargs)


def test_sql_keywords_work_as_names(tmp_db):
    """Identifiers are quoted, so a table called "order" is fine."""
    repo = scout_repository(schema=ScoutSchema(scouts_table="order", items_table="group"))
    repo.create_scout("s", None, "Thing", "q")
    assert repo.add_item(None, "Thing", "T", "c", "2026-01-01", None) is True
    assert [i["title"] for i in repo.list_items()] == ["T"]


def test_two_schemas_on_one_database_are_independent(tmp_db):
    a = scout_repository(schema=ScoutSchema(scouts_table="a_scouts", items_table="a_items"))
    b = scout_repository(schema=ScoutSchema(scouts_table="b_scouts", items_table="b_items"))
    a.create_scout("s", None, "X", "q")
    assert b.list_scouts() == [] and len(a.list_scouts()) == 1
