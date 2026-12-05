"""
FastAPI application entry point.

`create_app()` is the composition root: it mounts the domain-neutral core
routers, then every router the active domains declare, and runs the domains'
background jobs for the lifetime of the app. `app` is the default instance
(`uvicorn src.api.main:app`), serving the domains named in HERMES_DOMAINS.
"""

import logging
import os
from contextlib import asynccontextmanager
from typing import Iterable, Optional

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

load_dotenv()

from src.utils.logger import setup_agno_logging  # noqa: E402
setup_agno_logging()

from src.api.routers import chat, chat_page, health, session  # noqa: E402
from src.core.agents.registry import list_agents  # noqa: E402
from src.core.domain import Domain, get_active_domains, validate_domains  # noqa: E402
from src.core.scheduler import start_jobs, stop_jobs  # noqa: E402
from src.services.gemini_byom import cleanup_old_sessions, gemini_router  # noqa: E402
from src.utils.exceptions import register_exception_handlers  # noqa: E402

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def create_app(domains: Optional[Iterable[Domain]] = None) -> FastAPI:
    """Build the app for `domains` (default: HERMES_DOMAINS).

    The domains are stored on `app.state.domains`; request handlers build
    their team from there, so several apps can coexist in one process.
    """
    domains = validate_domains(domains if domains is not None else get_active_domains())

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        logger.info("Domains: %s | Registered agents: %s", [d.name for d in domains], list_agents())
        cleanup_old_sessions()
        tasks = start_jobs(job for d in domains for job in d.jobs)
        try:
            yield
        finally:
            await stop_jobs(tasks)

    app = FastAPI(title=domains[0].title, lifespan=lifespan)
    app.state.domains = domains

    cors_origins = [o.strip() for o in os.getenv("CORS_ORIGINS", "*").split(",") if o.strip()]
    app.add_middleware(CORSMiddleware, allow_origins=cors_origins, allow_methods=["*"], allow_headers=["*"])
    register_exception_handlers(app)

    # Static files first, as before: a later catch-all route cannot shadow them.
    # Named after the URL path ("/static" -> "static") so url_for("static", ...) works.
    for domain in domains:
        for mount in domain.static:
            app.mount(mount.url_path, StaticFiles(directory=str(mount.directory)),
                      name=mount.url_path.strip("/") or "root")

    # Core (domain-neutral) routes.
    app.include_router(health.router, prefix="/api")
    app.include_router(chat.router, prefix="/api")
    app.include_router(session.router, prefix="/api")
    app.include_router(gemini_router)

    # Domain routes.
    for domain in domains:
        for spec in domain.routers:
            app.include_router(spec.router, prefix=spec.prefix)

    # Generic chat page, unless a domain serves its own home page.
    if not any(getattr(r, "path", None) == "/" and "GET" in (getattr(r, "methods", None) or ()) for r in app.routes):
        app.include_router(chat_page.router)

    _reject_route_collisions(app)
    return app


def _reject_route_collisions(app: FastAPI) -> None:
    """Two handlers for the same method+path would silently shadow each other
    (first included wins), so overlapping core/domain routes are a startup error."""
    seen: dict[tuple[str, str], str] = {}
    for route in app.routes:
        methods = getattr(route, "methods", None) or {"MOUNT"}
        for method in methods:
            key = (method, route.path)
            if key in seen:
                raise ValueError(f"Route {method} {route.path} is declared twice ({seen[key]} and {route.name})")
            seen[key] = route.name


app = create_app()
