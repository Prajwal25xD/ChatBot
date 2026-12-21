"""FastAPI application entry point.

    uvicorn app.main:app --port 8010
"""
from __future__ import annotations

import threading
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api import chat, documents, tools
from app.core.config import get_settings
from app.core.logging import configure_logging, get_logger, log_event
from app.core.security import RateLimiter, client_key, get_current_user
from app.database import documents_repo
from app.database.connection import close_db, get_conn, init_db
from app.embeddings.service import get_embedding_service
from app.generation.llm import get_llm

settings = get_settings()
configure_logging(settings.log_level)
logger = get_logger("app")
limiter = RateLimiter(settings.rate_limit_per_minute)
_models = {"status": "loading", "error": None}


def _warm_up() -> None:
    """Loads the three local models once at startup so the first request is not slow."""
    try:
        from app.reranking.reranker import get_reranker
        from app.validation.nli import get_nli

        get_embedding_service().embed_query("warm up")
        get_reranker().score("warm up", ["warm up"])
        get_nli().score([("warm up", "warm up")])
        _models["status"] = "ready"
        log_event(logger, "models_ready")
    except Exception as exc:  # noqa: BLE001
        _models.update(status="failed", error=f"{type(exc).__name__}: {exc}"[:300])
        logger.exception("model_warm_up_failed")


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    with get_conn() as conn:  # register the active embedding model + its index up front
        documents_repo.get_or_create_embedding_model(conn, get_embedding_service().info)
    threading.Thread(target=_warm_up, name="model-warm-up", daemon=True).start()
    yield
    close_db()


app = FastAPI(title=settings.app_name, version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware, allow_origins=settings.cors_origin_list, allow_methods=["*"],
    allow_headers=["*"], expose_headers=["Content-Disposition"],
)


@app.middleware("http")
async def rate_limit(request: Request, call_next):
    if request.url.path.startswith("/api/") and request.url.path != "/api/health" \
            and request.method != "OPTIONS" and not limiter.allow(client_key(request)):
        return JSONResponse({"detail": "Rate limit exceeded. Try again in a minute."}, 429,
                            headers={"Retry-After": "60"})
    return await call_next(request)


@app.exception_handler(RequestValidationError)
async def validation_error(_: Request, exc: RequestValidationError):
    # Field locations and messages only; never echo the submitted values back.
    errors = [{"field": ".".join(str(p) for p in e["loc"][1:]), "message": e["msg"]}
              for e in exc.errors()]
    return JSONResponse({"detail": "Invalid request", "errors": errors}, 422)


@app.exception_handler(Exception)
async def unhandled_error(request: Request, exc: Exception):
    logger.error("unhandled_error", exc_info=exc, extra={"path": request.url.path})
    return JSONResponse({"detail": "Internal server error"}, 500)


app.include_router(documents.router)
app.include_router(chat.router)
app.include_router(tools.router)


@app.get("/api/health", tags=["system"])
def health():
    """Liveness plus the state of each dependency."""
    status = {"status": "ok", "models": dict(_models), "database": "ok", "llm": {}}
    try:
        with get_conn() as conn:
            model_id = documents_repo.get_or_create_embedding_model(conn, get_embedding_service().info)
            status["embeddings"] = {
                "active_model": settings.embedding_model, "dimension": settings.embedding_dimension,
                **documents_repo.embedding_status(conn, model_id)}
    except Exception as exc:  # noqa: BLE001
        status.update(status="degraded", database=f"unavailable ({type(exc).__name__})")
    llm = get_llm()
    available = llm.is_available()
    status["llm"] = {"provider": llm.provider, "model": llm.model, "available": available}
    if not available or _models["status"] == "failed":
        status["status"] = "degraded"
    return status


@app.get("/api/config", tags=["system"])
def config(_: str = Depends(get_current_user)):
    """Non-secret configuration, for the developer panel."""
    return settings.public_dict()
