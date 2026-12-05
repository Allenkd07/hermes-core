from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from src.services.memory import GLOBAL_MEMORY
from src.core.storage import session_repository

router = APIRouter()


# ── Legacy endpoints (used by GLOBAL_MEMORY / LLM context) ──────────────────

@router.get("/session/{session_id}")
async def get_session(session_id: str):
    session_data = GLOBAL_MEMORY.load(session_id)
    return {
        "session_id": session_id,
        "history": session_data.get("recent", []),
        "summary": session_data.get("summary", ""),
    }


# ── Persistent session endpoints (SQLite-backed) ─────────────────────────────

@router.get("/sessions")
async def list_sessions():
    return session_repository().list_sessions()


@router.get("/sessions/{session_id}/messages")
async def get_messages(session_id: str):
    return session_repository().get_messages(session_id)


@router.delete("/sessions/{session_id}")
async def delete_session(session_id: str):
    session_repository().delete_session(session_id)
    GLOBAL_MEMORY.save(session_id, {"summary": "", "recent": []})
    return {"status": "ok"}


class RegenerateBody(BaseModel):
    pass


@router.delete("/sessions/{session_id}/messages/last")
async def delete_last_message(session_id: str):
    session_repository().delete_last_assistant(session_id)
    return {"status": "ok"}
