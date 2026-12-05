"""
Chat endpoint — streams NDJSON events from the Agno Team.

Model priority:
  1. Gemini BYOM (if user connected their Google account)
  2. Default OpenRouter / configured LLM (fallback)
  3. Error message if neither is available
"""

import json
import uuid
import logging
import asyncio
from datetime import datetime
from typing import Optional
from functools import partial

from fastapi import APIRouter, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from src.core.domain import HookReply
from src.core.team import build_team
from src.core.storage import session_repository
from src.services.gemini_byom import get_gemini_model, _load_tokens
from src.utils.streaming import ndjson_line, stream_team_run

logger = logging.getLogger(__name__)
router = APIRouter()


async def _run_chat_hooks(domains, message: str, session_id: str) -> Optional[HookReply]:
    """First reply from the domains' chat hooks, in order; failing hooks are skipped."""
    for domain in domains:
        for hook in domain.chat_hooks:
            try:
                reply = await hook(message)
            except Exception as exc:
                logger.error("[%s] chat hook %s failed: %s", session_id[:8], getattr(hook, "__name__", hook), exc)
                continue
            if reply is not None:
                return reply
    return None

class ChatMessage(BaseModel):
    message: str
    session_id: Optional[str] = None
    gemini_id: Optional[str] = None  # browser-scoped id the Gemini token is stored under
    user_name: Optional[str] = None


@router.post("/chat")
async def chat(message: ChatMessage, request: Request):
    """Main streaming chat endpoint. Returns NDJSON events."""
    session_id = message.session_id or str(uuid.uuid4())
    title = message.message[:50] if message.message else "Chat"
    domains = request.app.state.domains  # this app's domains, not a process global

    async def response_generator():
        yield ndjson_line(status="processing", chunk="Working on it...\n\n")

        try:
            # 1. Domain chat hooks may answer directly (e.g. from a cache).
            reply = await _run_chat_hooks(domains, message.message, session_id)
            if reply is not None:
                if reply.tool_name:
                    # Show the UI the same tool-call progress as a normal turn.
                    yield ndjson_line(status="tool_call", tool=reply.tool_name)
                    await asyncio.sleep(0.1)
                    yield ndjson_line(status="tool_result", tool=reply.tool_name, elapsed=0.0)
                yield ndjson_line(status="streaming", chunk=reply.content)

                sessions = session_repository()
                sessions.upsert_session(session_id, title)
                sessions.add_message(session_id, "user", message.message)
                sessions.add_message(session_id, "assistant", reply.content)

                yield ndjson_line(
                    status="success",
                    session_id=session_id,
                    timestamp=datetime.now().isoformat(),
                    elapsed=0.0,
                    tools_called=1 if reply.tool_name else 0,
                )
                return

            # 2. Normal team turn.
            # Resolve the model BEFORE persisting the user's message, so a failed
            # turn (no connected model) doesn't leave a dangling question behind.
            gemini_model = await get_gemini_model(message.gemini_id or session_id)

            if gemini_model:
                logger.info(f"[{session_id[:8]}] Using Gemini BYOM model")
                tokens = _load_tokens(message.gemini_id or session_id)
                email = tokens.get("email", "") if tokens else ""
                logger.info("[Chat] resolved email from Gemini tokens: %s", email or "(empty)")
                
                # build_team calls the tool-selection APIs synchronously: keep it off the event loop.
                team = await asyncio.to_thread(
                    build_team, model=gemini_model, user_message=message.message, email=email, domains=domains)
                retry_factory = partial(build_team, model=gemini_model, user_message=message.message, email=email, domains=domains)
            else:
                yield ndjson_line(
                    status="error",
                    error="No AI model available. Please connect your Gemini account using the 'Connect Gemini' button at the top right.",
                    session_id=session_id,
                )
                return

            session_repository().upsert_session(session_id, title)
            session_repository().add_message(session_id, "user", message.message)
            history = session_repository().get_recent_for_llm(session_id)

            response_chunks: list[str] = []

            async for event_line in stream_team_run(
                team, message.message, history, session_id, runner_factory=retry_factory
            ):
                try:
                    d = json.loads(event_line)
                    if d.get("status") == "streaming" and d.get("chunk"):
                        response_chunks.append(d["chunk"])
                except Exception:
                    pass
                yield event_line

            full_response = "".join(response_chunks)
            if full_response:
                session_repository().add_message(session_id, "assistant", full_response)

        except Exception as e:
            logger.error(f"Chat error [{session_id}]: {e}")
            yield ndjson_line(
                status="error",
                error="Something went wrong while starting the chat. Please try again.",
                session_id=session_id,
            )

    return StreamingResponse(response_generator(), media_type="application/x-ndjson")
