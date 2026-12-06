"""VOXGUARD FastAPI application."""
import time
import uuid
from collections import deque
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy import text
from sqlalchemy.exc import OperationalError, SQLAlchemyError

from app.api import alerts, conversations, governance, insights
from app.core.config import get_settings
from app.core.logging import configure_logging, get_logger, log_event, request_id_ctx
from app.core.metrics import metrics
from app.db import session as db_session
from app.services import seed
from app.services.classifier import get_classifier

configure_logging()
log = get_logger("api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    s = get_settings()
    s.storage_dir.mkdir(parents=True, exist_ok=True)
    from app.db.models import Base

    Base.metadata.create_all(bind=db_session.engine)  # no-op when Alembic already migrated
    db_session.ensure_schema_columns(db_session.engine)
    db = db_session.SessionLocal()
    try:
        seed.bootstrap(db)
        if s.seed_demo_data:
            seed.seed_demo(db)
    finally:
        db.close()
    get_classifier()
    log_event(log, "startup complete", environment=s.environment)
    yield


settings = get_settings()
app = FastAPI(
    title="VOXGUARD API",
    version="1.0.0",
    description="AI voice-agent safety, compliance and invariant verification for financial services.",
    lifespan=lifespan,
    docs_url="/docs",
    openapi_url="/openapi.json",
)
app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origin_list, allow_credentials=False,
                   allow_methods=["*"], allow_headers=["*"], expose_headers=["X-Request-ID"])

_window: deque[float] = deque()


@app.middleware("http")
async def request_context(request: Request, call_next):
    rid = request.headers.get("X-Request-ID") or uuid.uuid4().hex
    token = request_id_ctx.set(rid)
    t0 = time.perf_counter()
    resp = None
    try:
        now = time.time()
        while _window and now - _window[0] > 60:
            _window.popleft()
        if request.method != "OPTIONS" and len(_window) >= settings.rate_limit_per_minute:
            resp = JSONResponse({"detail": "rate limit exceeded — retry later", "request_id": rid}, status_code=429,
                                headers={"Retry-After": "5"})
        else:
            _window.append(now)
            resp = await call_next(request)
    finally:
        request_id_ctx.reset(token)
    ms = (time.perf_counter() - t0) * 1000
    route = request.scope.get("route")
    metrics.observe(getattr(route, "path", request.url.path), resp.status_code, ms)
    resp.headers["X-Request-ID"] = rid
    resp.headers.setdefault("X-Content-Type-Options", "nosniff")
    resp.headers.setdefault("X-Frame-Options", "DENY")
    resp.headers.setdefault("Referrer-Policy", "no-referrer")
    if resp.status_code >= 500 or ms > 2000:
        log_event(log, "request", method=request.method, path=request.url.path, status=resp.status_code,
                  duration_ms=round(ms, 2), request_id=rid)
    return resp


@app.exception_handler(OperationalError)
async def db_unavailable(request: Request, exc: OperationalError):
    log.error("database unavailable: %s", exc)
    return JSONResponse({"detail": "database unavailable", "request_id": request_id_ctx.get()}, status_code=503)


@app.exception_handler(SQLAlchemyError)
async def db_error(request: Request, exc: SQLAlchemyError):
    log.exception("database error")
    return JSONResponse({"detail": "database error", "request_id": request_id_ctx.get()}, status_code=500)


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, exc: RequestValidationError):
    return JSONResponse(
        {"detail": "validation error", "errors": jsonable_encoder(exc.errors()), "request_id": request_id_ctx.get()},
        status_code=422,
    )


@app.exception_handler(Exception)
async def unhandled(request: Request, exc: Exception):
    log.exception("unhandled error")
    return JSONResponse({"detail": "internal server error", "request_id": request_id_ctx.get()}, status_code=500)


@app.get("/health", tags=["health"], summary="Liveness")
async def health():
    return {"status": "ok", "service": "voxguard-api"}


@app.get("/health/ready", tags=["health"], summary="Readiness (DB + classifier)")
def ready():
    checks = {}
    try:
        with db_session.engine.connect() as c:
            c.execute(text("SELECT 1"))
        checks["database"] = "ok"
    except Exception as exc:
        checks["database"] = f"error: {exc.__class__.__name__}"
    clf = get_classifier()
    checks["ml_classifier"] = "ok" if clf.available else f"unavailable: {clf.error}"
    ok = checks["database"] == "ok"
    body = {"status": "ready" if ok else "not_ready", "checks": checks,
            "note": "analyses run with ML unavailable are marked UNVERIFIED, never SAFE"}
    return JSONResponse(body, status_code=200 if ok else 503)


for r in (conversations.router, conversations.audio_router, alerts.router, governance.router, insights.router):
    app.include_router(r, prefix=settings.api_prefix)
