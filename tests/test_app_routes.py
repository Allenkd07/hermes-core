"""Core HTTP surface with the default (example) domain."""

from fastapi.testclient import TestClient

from src.api.main import app


def _route_table():
    rows = []
    for route in app.routes:
        methods = sorted(getattr(route, "methods", None) or ["MOUNT"])
        rows.extend(f"{m} {route.path}" for m in methods)
    return sorted(rows)


def test_route_table_snapshot(snapshot):
    snapshot("routes", _route_table())


def test_app_title(snapshot):
    snapshot("app_title", app.title)


def test_health_endpoint():
    # No `with` block: the lifespan (background jobs hitting the network) must not run.
    client = TestClient(app)
    resp = client.get("/api/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "healthy"
    assert body["framework"] == "agno"


def test_generic_chat_page_renders():
    resp = TestClient(app).get("/")
    assert resp.status_code == 200 and "<title>" in resp.text


def test_session_endpoints_use_store(tmp_store):
    tmp_store.upsert_session("s1", "Hello")
    tmp_store.add_message("s1", "user", "hi")
    tmp_store.add_message("s1", "assistant", "hey")

    client = TestClient(app)
    assert [s["id"] for s in client.get("/api/sessions").json()] == ["s1"]
    assert client.get("/api/sessions/s1/messages").json() == [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hey"},
    ]
    assert client.delete("/api/sessions/s1/messages/last").json() == {"status": "ok"}
    assert tmp_store.get_messages("s1") == [{"role": "user", "content": "hi"}]
