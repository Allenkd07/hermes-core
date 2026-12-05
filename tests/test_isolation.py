"""The test harness itself: no network, no real .env, no repo-root databases."""

import asyncio
import os
import socket
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).parent.parent


def test_sync_connect_blocked():
    with pytest.raises(RuntimeError, match="blocked"):
        socket.create_connection(("127.0.0.2", 9), timeout=1)


def test_dns_blocked():
    with pytest.raises(RuntimeError, match="blocked"):
        socket.getaddrinfo("example.com", 443)


async def test_asyncio_connect_blocked():
    with pytest.raises(RuntimeError, match="blocked"):
        await asyncio.open_connection("127.0.0.2", 9)


def test_dotenv_not_loaded():
    from src.core.settings import get_settings

    assert get_settings().llm_api_key == "test-llm-key"
    assert os.environ["GOOGLE_CLIENT_SECRET"] == ""


def test_databases_live_outside_the_repo():
    import src.services.gemini_byom as byom
    from src.core.storage import get_database, reset_database

    reset_database()  # the real default, not a test's tmp_db
    for path in (get_database().path, byom.DB_FILE, byom.KEY_FILE):
        assert REPO_ROOT not in Path(path).resolve().parents, path
