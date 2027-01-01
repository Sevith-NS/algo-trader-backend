"""Flint API: FastAPI app factory.

The browser never calls this service directly. The Next.js server forwards
requests with the user's Clerk session token, so there is no CORS policy at
all: a browser on another origin gets no permission to read responses.

Run locally:  uvicorn flint_api.main:app --port 5000
"""
from contextlib import asynccontextmanager

import anyio
from fastapi import Depends, FastAPI

from . import db, errors
from .middleware import RequestContext, redact_logs
from .security import Principal, current_user
from .settings import settings


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    yield
    db.close()


# One check at a time. The route is public, and its thread comes from the ones all routes share.
_ready_check = anyio.CapacityLimiter(1)


def create_app() -> FastAPI:
    redact_logs()
    app = FastAPI(
        title="Flint API",
        version="2.0.0",
        lifespan=_lifespan,
        # No public schema or docs UI: the API surface is not advertised.
        openapi_url=None, docs_url=None, redoc_url=None,
    )
    errors.install(app)
    app.add_middleware(RequestContext, max_body_bytes=settings.max_body_bytes)

    @app.get("/api/health", include_in_schema=False)
    def health():
        return {"status": "ok"}

    @app.get("/api/health/ready", include_in_schema=False)
    async def ready():
        """Can signed-in requests work? For an uptime monitor. The cause goes to the log only."""
        try:
            with anyio.fail_after(2):
                await anyio.to_thread.run_sync(db.check_ready, abandon_on_cancel=True, limiter=_ready_check)
        except Exception as exc:
            raise errors.Unavailable("Polaris isn't ready yet. Try again in a moment.") from exc
        return {"status": "ok"}

    @app.get("/api/session")
    def session(user: Principal = Depends(current_user)):
        """Echo the verified identity. Used by the frontend to confirm the token path works."""
        return {"user_id": user.user_id}

    from .routers import register
    register(app)
    return app


app = create_app()
