"""
NDJSON streaming helpers for the chat endpoint.

Emits structured events the frontend already understands:
  {"status": "processing", "chunk": "..."}
  {"status": "tool_call",  "tool": "get_weather"}
  {"status": "tool_result","tool": "get_weather", "elapsed": 1.23}
  {"status": "streaming",  "chunk": "..."}
  {"status": "success",    "session_id": "...", "timestamp": "..."}
  {"status": "error",      "error": "...", "session_id": "..."}

Agno event names (PascalCase in team mode, may be None for bare agents):
  TeamRunContent    — content token from the member agent routed by the Team
  ToolCallStarted   — tool invocation began
  ToolCallCompleted — tool invocation finished (content = "fn(args) completed in Xs")
  ModelRequestStarted / ModelRequestCompleted — LLM round trip boundaries
  RunStarted / RunCompleted / TeamRunCancelled — lifecycle markers
"""

import re
import json
import time
import asyncio
import logging
from datetime import datetime
from typing import AsyncGenerator, Any, Callable, Optional

from src.utils.model_builder import rotate_key

logger = logging.getLogger(__name__)


_MAX_RETRIES = 3
_RETRY_DELAYS = [1, 2, 4]  # seconds, indexed by attempt number


def _is_rate_limit(exc: Exception) -> bool:
    msg = str(exc).lower()
    return (
        "rate limit" in msg
        or "ratelimit" in msg
        or "too many requests" in msg
        or "429" in msg
        or type(exc).__name__ in ("RateLimitError", "RateLimitException")
    )


def _is_overloaded(exc: Exception) -> bool:
    """Transient server-side failures worth retrying (e.g. Gemini 503 UNAVAILABLE)."""
    msg = str(exc).lower()
    return (
        "503" in msg
        or "unavailable" in msg
        or "overloaded" in msg
        or "500" in msg
        or "internal error" in msg
        or "502" in msg
        or "504" in msg
        or "deadline" in msg
    )


def _friendly_error(exc: Exception) -> str:
    """Map an exception to a clean, user-facing message (never leak raw objects)."""
    msg = str(exc).lower()
    if _is_overloaded(exc):
        return "The AI service is temporarily unavailable. Please try again in a moment."
    if _is_rate_limit(exc):
        return "Too many requests right now. Please wait a few seconds and try again."
    if "api key" in msg or "unauthorized" in msg or "401" in msg or "permission" in msg or "invalid" in msg and "token" in msg:
        return "Your Gemini connection has expired. Please reconnect your Google account."
    return "Something went wrong while generating a response. Please try again."


def ndjson_line(**kwargs) -> str:
    """Serialize a dict as a single NDJSON line."""
    return json.dumps(kwargs) + "\n"


def _extract_tool_name(chunk) -> str:
    """
    Pull a human-readable tool name from a ToolCallStarted / ToolCallCompleted chunk.
    Agno stores the execution object in chunk.tool; the function name is inside it.
    """
    # 1. Direct tool_name attribute
    name = getattr(chunk, "tool_name", None)
    if isinstance(name, str) and name:
        return name

    # 2. Look in tool_calls list
    tool_calls = getattr(chunk, "tool_calls", None)
    if tool_calls and isinstance(tool_calls, list):
        first = tool_calls[0]
        if isinstance(first, dict):
            if "function" in first and isinstance(first["function"], dict):
                return first["function"].get("name", "unknown")
            return first.get("name", "unknown")
        if hasattr(first, "function") and hasattr(first.function, "name"):
            return first.function.name
        if hasattr(first, "name"):
            return first.name

    # 3. Look in tools list
    tools = getattr(chunk, "tools", None)
    if tools and isinstance(tools, list):
        first = tools[0]
        if hasattr(first, "name"):
            return first.name
        if isinstance(first, dict):
            return first.get("name", "unknown")

    # 4. Check chunk.tool as an object or ToolExecution repr string
    tool_obj = getattr(chunk, "tool", None)
    if isinstance(tool_obj, str):
        if not tool_obj.startswith("ToolExecution"):
            return tool_obj
        m = re.search(r"function='([^']+)'", tool_obj)
        if m:
            return m.group(1)
    elif tool_obj:
        name = getattr(tool_obj, "tool_name", None)
        if isinstance(name, str) and name:
            return name
        if hasattr(tool_obj, "name"):
            return tool_obj.name
        if hasattr(tool_obj, "function_name"):
            return tool_obj.function_name

    # ToolCallCompleted: content = "function_name(args) completed in Xs"
    content = getattr(chunk, "content", "") or ""
    m = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\(", content)
    if m:
        return m.group(1)

    logger.error("COULD NOT EXTRACT TOOL NAME! chunk type: %s, vars: %s, dir: %s", type(chunk), getattr(chunk, '__dict__', {}), dir(chunk))
    return "unknown"


async def stream_team_run(
    runner,
    message: str,
    history: list,
    session_id: str,
    runner_factory: Optional[Callable] = None,
    attempt: int = 0,
) -> AsyncGenerator[str, None]:
    """
    Drive a Team or Agent arun() and emit structured NDJSON events.

    Team mode (route):
      The member agent emits intermediate narration before every tool call
      ("I'll look that up…") and again after ("Let me try again…").
      Only the FINAL narration (after the last tool call) is useful.
      Strategy: buffer TeamRunContent chunks; clear the buffer on every
      ToolCallStarted so that only the post-last-tool content is emitted.

    Bare Agent mode (endpoints that run one agent directly):
      Content chunks have event=None or a non-tool event; stream them as-is.
    """
    tool_calls: list[dict] = []
    start_time = time.time()
    tool_start: dict[str, float] = {}
    is_team = hasattr(runner, "members")
    agent_name = getattr(runner, "name", None) or type(runner).__name__
    model_name = "unknown"
    # Try to resolve model name from runner or its members
    try:
        m = getattr(runner, "model", None)
        if m:
            model_name = getattr(m, "id", None) or getattr(m, "model", None) or str(m)
    except Exception:
        pass

    # Team: accumulate content here; cleared on each new tool call
    content_buffer: list[str] = []
    # Track whether we've already streamed visible content — if so we cannot
    # safely retry (it would duplicate output). Team mode buffers until the end,
    # so this only guards bare-agent live streaming.
    emitted = False

    try:
        async for chunk in runner.arun(message, messages=history, stream=True):
            if chunk is None:
                continue

            event = getattr(chunk, "event", None)
            logger.debug("[stream] event=%s content=%r", event, getattr(chunk, "content", None))

            # Capture the routed member agent name (Team mode)
            if is_team and event in ("RunStarted",):
                member_name = getattr(chunk, "agent_name", None) or getattr(chunk, "name", None)
                if member_name:
                    agent_name = f"{agent_name} → {member_name}"
                    # Also try to grab the member's model
                    for member in getattr(runner, "members", []):
                        if getattr(member, "name", None) == member_name:
                            mm = getattr(member, "model", None)
                            if mm:
                                model_name = getattr(mm, "id", None) or getattr(mm, "model", None) or str(mm)
                            break

            # ── Tool call started ─────────────────────────────────────────
            if event in ("tool_call_start", "ToolCallStarted"):
                tool_name = _extract_tool_name(chunk)
                tool_start[tool_name] = time.time()
                content_buffer.clear()          # discard intermediate narration
                yield ndjson_line(status="tool_call", tool=tool_name)

            # ── Tool call completed ───────────────────────────────────────
            elif event in ("tool_call_completed", "ToolCallCompleted"):
                tool_name = _extract_tool_name(chunk)
                elapsed = round(time.time() - tool_start.pop(tool_name, start_time), 2)
                tool_calls.append({"name": tool_name, "time": elapsed})
                yield ndjson_line(status="tool_result", tool=tool_name, elapsed=elapsed)

            # ── Content token ─────────────────────────────────────────────
            elif chunk.content and event not in (
                "tool_call_delta", "ToolCallDelta",
                "thinking", "thinking_delta", "ThinkingDelta",
                "reasoning", "reasoning_delta",
                "ModelRequestStarted", "ModelRequestCompleted",
                "RunStarted", "RunCompleted", "TeamRunCancelled",
            ):
                if is_team:
                    # Buffer; only emit after run ends (see below)
                    content_buffer.append(chunk.content)
                else:
                    emitted = True
                    yield ndjson_line(status="streaming", chunk=chunk.content)

        # ── After stream ends: emit buffered team content ─────────────────
        if is_team:
            for c in content_buffer:
                if c:
                    yield ndjson_line(status="streaming", chunk=c)


        total_time = round(time.time() - start_time, 2)
        tool_details = [{"tool": t["name"], "latency_s": t["time"]} for t in tool_calls]

        # ── Structured diagnostics log ────────────────────────────────────
        log_lines = [
            f"Session  : {session_id[:8]}",
            f"Agent    : {agent_name}",
            f"Model    : {model_name}",
            f"Latency  : {total_time}s",
            f"Tools ({len(tool_calls)}):",
        ]
        for td in tool_details:
            log_lines.append(f"  - {td['tool']:40s} {td['latency_s']:>6.2f}s")
        if not tool_details:
            log_lines.append("  (none)")
        logger.info("\n--- REVIEW DIAGNOSTICS ---\n%s\n--------------------------", "\n".join(log_lines))

        yield ndjson_line(
            status="success",
            session_id=session_id,
            timestamp=datetime.now().isoformat(),
            elapsed=total_time,
            agent=agent_name,
            model=model_name,
            tools_called=len(tool_calls),
            tool_details=tool_details,
        )

    except Exception as e:
        can_retry = runner_factory is not None and not emitted and attempt < _MAX_RETRIES

        # Rate limit (429): rotate to the next API key and retry.
        if _is_rate_limit(e) and can_retry and rotate_key():
            logger.warning("Rate limit on session %s — retrying with next key (attempt %d)", session_id, attempt + 1)
            async for event in stream_team_run(
                runner_factory(), message, history, session_id,
                runner_factory=runner_factory, attempt=attempt + 1,
            ):
                yield event

        # Transient server error (e.g. Gemini 503 UNAVAILABLE): back off and retry.
        elif _is_overloaded(e) and can_retry:
            delay = _RETRY_DELAYS[min(attempt, len(_RETRY_DELAYS) - 1)]
            logger.warning("Transient error on session %s — retrying in %ss (attempt %d): %s", session_id, delay, attempt + 1, e)
            yield ndjson_line(status="processing", chunk="The AI service is busy — retrying…\n\n")
            await asyncio.sleep(delay)
            async for event in stream_team_run(
                runner_factory(), message, history, session_id,
                runner_factory=runner_factory, attempt=attempt + 1,
            ):
                yield event

        else:
            logger.error("Stream error for session %s: %s", session_id, e)
            yield ndjson_line(status="error", error=_friendly_error(e), session_id=session_id)
