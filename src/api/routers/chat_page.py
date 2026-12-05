"""
Generic chat page, served at "/" when no active domain provides its own "/".

It talks to the core endpoints only: POST /api/chat (NDJSON stream) and
/auth/google/* (bring-your-own Gemini), so it works for any domain.
"""

from pathlib import Path

from fastapi import APIRouter, Request
from fastapi.templating import Jinja2Templates

TEMPLATES_DIR = Path(__file__).resolve().parent.parent / "templates"
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

router = APIRouter()


@router.get("/", include_in_schema=False)
async def chat_page(request: Request):
    domains = request.app.state.domains
    return templates.TemplateResponse(
        request,
        "chat.html",
        {"title": request.app.title, "domains": [d.name for d in domains]},
        headers={"Cache-Control": "no-store"},
    )
