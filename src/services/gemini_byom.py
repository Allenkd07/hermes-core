

import os
import sqlite3
import time
import logging
import html
from typing import Optional
from urllib.parse import urlencode

import httpx
from cryptography.fernet import Fernet, InvalidToken
from fastapi import APIRouter, Request
from fastapi.responses import RedirectResponse, HTMLResponse, JSONResponse

from agno.models.google import Gemini

logger = logging.getLogger(__name__)

# ─── Configuration ───────────────────────────────────────────────────────────

GOOGLE_CLIENT_ID = os.getenv("GOOGLE_CLIENT_ID", "")
GOOGLE_CLIENT_SECRET = os.getenv("GOOGLE_CLIENT_SECRET", "")
# Used only when a request has no Host header (see _redirect_uri).
GOOGLE_REDIRECT_URI = os.getenv("GOOGLE_REDIRECT_URI", "http://localhost:8000/auth/google/callback")

GOOGLE_AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
GOOGLE_TOKEN_URL = "https://oauth2.googleapis.com/token"
GOOGLE_USERINFO_URL = "https://www.googleapis.com/oauth2/v2/userinfo"
SCOPES = "openid email https://www.googleapis.com/auth/generative-language.retriever"

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

DB_FILE = os.getenv("BYOM_DB_FILE", "byom_tokens.db")
KEY_FILE = os.getenv("BYOM_KEY_FILE", ".byom_key")
TOKEN_REFRESH_BUFFER = 300  # Refresh 5 minutes before expiry
SESSION_MAX_AGE_DAYS = 7    # Auto-cleanup sessions older than this


# ─── Encryption ──────────────────────────────────────────────────────────────

def _get_encryption_key() -> bytes:
    """Load or generate the Fernet encryption key.

    Priority:
      1. BYOM_ENCRYPTION_KEY environment variable
      2. .byom_key file (auto-generated on first run)
    """
    env_key = os.getenv("BYOM_ENCRYPTION_KEY", "")
    if env_key:
        return env_key.encode() if isinstance(env_key, str) else env_key

    if os.path.exists(KEY_FILE):
        with open(KEY_FILE, "rb") as f:
            return f.read().strip()

    # First run — generate and persist a new key
    key = Fernet.generate_key()
    try:
        with open(KEY_FILE, "wb") as f:
            f.write(key)
        logger.info("Generated new BYOM encryption key → %s", KEY_FILE)
    except Exception as e:
        logger.error("Failed to save encryption key to %s: %s", KEY_FILE, e)
    return key


# Cache the Fernet instance at module level (key doesn't change at runtime)
_fernet: Optional[Fernet] = None


def _get_fernet() -> Fernet:
    global _fernet
    if _fernet is None:
        _fernet = Fernet(_get_encryption_key())
    return _fernet


def _encrypt(plaintext: str) -> str:
    """Encrypt a string and return URL-safe base64 ciphertext."""
    if not plaintext:
        return ""
    return _get_fernet().encrypt(plaintext.encode()).decode()


def _decrypt(ciphertext: str) -> str:
    """Decrypt a URL-safe base64 ciphertext back to string."""
    if not ciphertext:
        return ""
    return _get_fernet().decrypt(ciphertext.encode()).decode()


# ─── SQLite Token Store ──────────────────────────────────────────────────────

_db_initialized = False


def _get_db() -> sqlite3.Connection:
    """Return a connection with WAL mode enabled."""
    conn = sqlite3.connect(DB_FILE, timeout=10)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA busy_timeout=5000;")
    return conn


def _init_db():
    """Create the tokens table if it doesn't exist (idempotent)."""
    global _db_initialized
    if _db_initialized:
        return
    with _get_db() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS byom_tokens (
                session_id    TEXT PRIMARY KEY,
                access_token  TEXT NOT NULL,
                refresh_token TEXT,
                expires_at    REAL NOT NULL,
                email         TEXT DEFAULT '',
                updated_at    REAL NOT NULL
            )
        """)
    _db_initialized = True


def cleanup_old_sessions():
    """Remove sessions that haven't been updated for SESSION_MAX_AGE_DAYS.

    Called on server startup from the FastAPI lifespan.
    """
    _init_db()
    cutoff = time.time() - (SESSION_MAX_AGE_DAYS * 86400)
    try:
        with _get_db() as conn:
            cursor = conn.execute(
                "DELETE FROM byom_tokens WHERE updated_at < ?", (cutoff,)
            )
            if cursor.rowcount > 0:
                logger.info("Cleaned up %d stale BYOM session(s)", cursor.rowcount)
    except Exception as e:
        logger.error("Failed to cleanup old BYOM sessions: %s", e)


# ─── Token Operations ────────────────────────────────────────────────────────

def _store_tokens(session_id: str, token_data: dict, email: str = ""):
    """Save OAuth tokens for a session, preserving existing refresh_token if not returned."""
    _init_db()

    access_token = token_data["access_token"]
    refresh_token = token_data.get("refresh_token")
    expires_at = time.time() + token_data.get("expires_in", 3600)
    now = time.time()

    enc_access = _encrypt(access_token)

    with _get_db() as conn:
        if refresh_token:
            enc_refresh = _encrypt(refresh_token)
        else:
            # Preserve existing refresh token if new one is not provided
            row = conn.execute(
                "SELECT refresh_token FROM byom_tokens WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            enc_refresh = row[0] if row else None

        # Upsert: try update first, insert if not exists
        updated = conn.execute(
            """UPDATE byom_tokens
               SET access_token = ?, refresh_token = COALESCE(?, refresh_token),
                   expires_at = ?, email = ?, updated_at = ?
               WHERE session_id = ?""",
            (enc_access, enc_refresh, expires_at, email, now, session_id),
        ).rowcount

        if not updated:
            conn.execute(
                """INSERT INTO byom_tokens
                   (session_id, access_token, refresh_token, expires_at, email, updated_at)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (session_id, enc_access, enc_refresh, expires_at, email, now),
            )


def _load_tokens(session_id: str) -> Optional[dict]:
    """Load and decrypt tokens for a session. Returns None if not found."""
    _init_db()
    with _get_db() as conn:
        row = conn.execute(
            "SELECT access_token, refresh_token, expires_at, email FROM byom_tokens WHERE session_id = ?",
            (session_id,),
        ).fetchone()

    if not row:
        return None

    enc_access, enc_refresh, expires_at, email = row
    try:
        return {
            "access_token": _decrypt(enc_access),
            "refresh_token": _decrypt(enc_refresh) if enc_refresh else None,
            "expires_at": expires_at,
            "email": email or "",
        }
    except InvalidToken:
        logger.error("Failed to decrypt tokens for session %s (key mismatch?)", session_id[:8])
        # Remove corrupted entry
        _delete_session(session_id)
        return None


def _delete_session(session_id: str):
    """Remove a session's tokens from the database."""
    _init_db()
    with _get_db() as conn:
        conn.execute("DELETE FROM byom_tokens WHERE session_id = ?", (session_id,))


async def _refresh_token(session_id: str) -> Optional[str]:
    """Refresh an expired OAuth access token using the stored refresh token asynchronously."""
    tokens = _load_tokens(session_id)
    if not tokens or not tokens.get("refresh_token"):
        return None
    try:
        async with httpx.AsyncClient() as client:
            r = await client.post(GOOGLE_TOKEN_URL, data={
                "client_id": GOOGLE_CLIENT_ID,
                "client_secret": GOOGLE_CLIENT_SECRET,
                "refresh_token": tokens["refresh_token"],
                "grant_type": "refresh_token",
            })
            if r.status_code != 200:
                logger.error("Token refresh failed: %s", r.text)
                _delete_session(session_id)
                return None

            data = r.json()
            new_access = data["access_token"]
            expires_at = time.time() + data.get("expires_in", 3600)
            now = time.time()

            enc_access = _encrypt(new_access)
            with _get_db() as conn:
                conn.execute(
                    "UPDATE byom_tokens SET access_token = ?, expires_at = ?, updated_at = ? WHERE session_id = ?",
                    (enc_access, expires_at, now, session_id),
                )
            return new_access
    except Exception as e:
        logger.error("Token refresh exception: %s", e)
        return None


async def _ensure_valid_token(session_id: str) -> Optional[dict]:
    """Load tokens for a session, auto-refreshing if near expiry."""
    tokens = _load_tokens(session_id)
    if not tokens:
        return None

    if time.time() > tokens["expires_at"] - TOKEN_REFRESH_BUFFER:
        logger.info("Token near expiry for %s, refreshing...", session_id[:8])
        new_access = await _refresh_token(session_id)
        if not new_access:
            return None
        # Reload after refresh
        tokens = _load_tokens(session_id)

    return tokens


# ─── Model Builder ───────────────────────────────────────────────────────────

async def get_gemini_model(session_id: str):
    """Return an Agno Gemini model using the user's OAuth credentials.

    Returns None if the user hasn't connected Gemini for this session.
    Builds a google.genai.Client with a dummy key and patches the request
    headers with the user's OAuth token to bypass Google GenAI SDK limitations.
    """
    tokens = await _ensure_valid_token(session_id)
    if not tokens:
        env_api_key = os.getenv("GEMINI_API_KEY")
        if env_api_key:
            logger.info("BYOM tokens not found for session %s, falling back to GEMINI_API_KEY from env", session_id)
            return Gemini(id=GEMINI_MODEL, api_key=env_api_key)
        return None

    from google import genai
    from google.genai.types import HttpOptions

    # Instantiate the client with a dummy key to bypass SDK validation.
    # Pass the Bearer token inside HttpOptions headers.
    http_options = HttpOptions(
        headers={"Authorization": f"Bearer {tokens['access_token']}"}
    )
    genai_client = genai.Client(api_key="dummy_api_key", http_options=http_options)

    # Safely strip the dummy API key header from internal options
    # so Google's servers don't see conflicting authentication methods.
    try:
        if hasattr(genai_client, "_api_client"):
            api_client = genai_client._api_client
            api_client.api_key = None
            if hasattr(api_client, "_http_options") and api_client._http_options.headers:
                api_client._http_options.headers.pop("x-goog-api-key", None)
    except Exception as e:
        logger.error("Failed to safely patch genai.Client internal headers: %s", e)

    return Gemini(id=GEMINI_MODEL, client=genai_client)


async def get_gemini_status(session_id: str) -> dict:
    """Returns connection status for the frontend."""
    tokens = await _ensure_valid_token(session_id)
    if not tokens:
        return {"connected": False}
    expired = time.time() > tokens["expires_at"] - 60
    return {
        "connected": not expired,
        "email": tokens.get("email", ""),
        "model": GEMINI_MODEL,
    }


# ─── FastAPI Routes ──────────────────────────────────────────────────────────

gemini_router = APIRouter(prefix="/auth/google", tags=["Gemini BYOM"])


def _redirect_uri(request: Request) -> str:
    """Build the OAuth callback URL for the domain the request actually came in on.

    The same backend can be served on several domains. Behind nginx the real external host is in the Host header and
    the scheme in X-Forwarded-Proto, so the user is returned to whichever domain
    they started on. Each resulting URL must be registered in the OAuth client's
    Authorized redirect URIs. Falls back to GOOGLE_REDIRECT_URI if host is absent.
    """
    host = request.headers.get("host", "")
    proto = request.headers.get("x-forwarded-proto") or request.url.scheme or "https"
    if host:
        return f"{proto}://{host}/auth/google/callback"
    return GOOGLE_REDIRECT_URI


@gemini_router.get("/login")
async def google_login(request: Request, session_id: str = "default"):
    """Redirect user to Google OAuth consent screen."""
    if not GOOGLE_CLIENT_ID:
        return JSONResponse(
            {"error": "GOOGLE_CLIENT_ID not configured"}, status_code=500
        )
    params = {
        "client_id": GOOGLE_CLIENT_ID,
        "response_type": "code",
        "scope": SCOPES,
        "redirect_uri": _redirect_uri(request),
        "access_type": "offline",
        "prompt": "consent",
        "state": session_id,
    }
    return RedirectResponse(f"{GOOGLE_AUTH_URL}?{urlencode(params)}")


@gemini_router.get("/callback")
async def google_callback(request: Request, code: str, state: str = "default"):
    """Exchange authorization code for tokens and store them."""
    async with httpx.AsyncClient() as client:
        r = await client.post(GOOGLE_TOKEN_URL, data={
            "code": code,
            "client_id": GOOGLE_CLIENT_ID,
            "client_secret": GOOGLE_CLIENT_SECRET,
            "redirect_uri": _redirect_uri(request),
            "grant_type": "authorization_code",
        })
        if r.status_code != 200:
            return HTMLResponse(
                _result_page(False, r.json().get("error_description", "Unknown error"))
            )

        token_data = r.json()
        email = ""
        try:
            ui = await client.get(
                GOOGLE_USERINFO_URL,
                headers={"Authorization": f"Bearer {token_data['access_token']}"},
            )
            if ui.status_code == 200:
                email = ui.json().get("email", "")
        except Exception:
            pass

        _store_tokens(state, token_data, email)
    return HTMLResponse(_result_page(True, email))


@gemini_router.get("/status/{session_id}")
async def gemini_status(session_id: str):
    return await get_gemini_status(session_id)


@gemini_router.post("/disconnect/{session_id}")
async def gemini_disconnect(session_id: str):
    _delete_session(session_id)
    return {"disconnected": True}


# ─── OAuth Callback HTML ────────────────────────────────────────────────────

def _result_page(success: bool, detail: str) -> str:
    icon = "✅" if success else "❌"
    title = "Gemini Connected!" if success else "Connection Failed"
    escaped_detail = html.escape(detail)
    sub = f"Signed in as <strong>{escaped_detail}</strong>" if success else escaped_detail
    return f"""<!DOCTYPE html>
<html><head><title>{title}</title></head>
<body style="font-family:system-ui,sans-serif;display:flex;align-items:center;justify-content:center;min-height:100vh;margin:0;background:#f8fafc">
<div style="text-align:center;background:white;border-radius:16px;padding:40px 48px;box-shadow:0 4px 24px rgba(0,0,0,.08)">
  <div style="font-size:48px;margin-bottom:12px">{icon}</div>
  <h2 style="margin:0 0 8px;color:#1e293b">{title}</h2>
  <p style="color:#64748b;margin:0">{sub}</p>
  <p style="color:#94a3b8;font-size:13px;margin-top:16px">This window will close automatically...</p>
</div>
<script>
  if(window.opener)window.opener.postMessage({{type:'gemini_auth',success:{str(success).lower()}}},'*');
  setTimeout(()=>window.close(),2000);
</script>
</body></html>"""
