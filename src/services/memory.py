"""
Session memory — per-session chat history with optional summarization.
"""

from typing import List, Dict, Any
from datetime import datetime
import logging

logger = logging.getLogger(__name__)


class SessionMemory:
    def __init__(self, max_recent_messages: int = 6):
        self.sessions: Dict[str, Dict[str, Any]] = {}
        self.max_recent = max_recent_messages

    def load(self, session_id: str) -> Dict[str, Any]:
        if not session_id:
            session_id = "default_session"
        if session_id not in self.sessions:
            self.sessions[session_id] = {
                "summary": "",
                "recent": [],
                "last_accessed": datetime.now().isoformat(),
            }
        return self.sessions[session_id]

    def add_message(self, session_id: str, role: str, content: str):
        session = self.load(session_id)
        session["recent"].append({"role": role, "content": content})
        session["last_accessed"] = datetime.now().isoformat()
        self.sessions[session_id] = session

    def save(self, session_id: str, data: Dict[str, Any]):
        if not session_id:
            session_id = "default_session"
        data["last_accessed"] = datetime.now().isoformat()
        self.sessions[session_id] = data

    def get_messages_for_llm(self, session_id: str) -> List[Dict[str, str]]:
        session = self.load(session_id)
        messages = []
        if session["summary"]:
            messages.append({
                "role": "system",
                "content": f"PREVIOUS CONVERSATION SUMMARY: {session['summary']}",
            })
        messages.extend(session["recent"])
        return messages


GLOBAL_MEMORY = SessionMemory()
