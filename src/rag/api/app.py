"""Aplicación FastAPI: ciclo de vida, logging y middleware.

    uvicorn rag.api.app:app --port 8000
"""

from __future__ import annotations

import json
import logging
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool

from rag.api.routes import router
from rag.config import get_settings
from rag.pipeline import RAGPipeline

log = logging.getLogger("rag.api")


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {"ts": self.formatTime(record), "level": record.levelname, "logger": record.name,
                   "msg": record.getMessage(), **getattr(record, "fields", {})}
        return json.dumps(payload, ensure_ascii=False)


@asynccontextmanager
async def lifespan(app: FastAPI):
    s = get_settings()
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    logging.basicConfig(level=s.log_level, handlers=[handler], force=True)
    logging.getLogger("httpx").setLevel(logging.WARNING)

    app.state.pipeline, app.state.startup_error = None, None
    try:  # índice y clientes se cargan una sola vez
        app.state.pipeline = await run_in_threadpool(RAGPipeline.from_settings, s)
        log.info("pipeline listo", extra={"fields": {"collection": s.active_collection, "reranker": s.reranker}})
    except Exception as e:  # noqa: BLE001 - la API arranca igual y /ready lo informa
        app.state.startup_error = str(e)
        log.error("pipeline no disponible: %s", e)
    yield


app = FastAPI(
    title="ISLP RAG API",
    description="Preguntas y respuestas sobre *An Introduction to Statistical Learning with Python*.",
    version="0.2.0",
    lifespan=lifespan,
)
app.include_router(router)


@app.middleware("http")
async def access_log(request: Request, call_next):
    rid = request.headers.get("x-request-id", uuid.uuid4().hex[:12])
    t0 = time.perf_counter()
    response = await call_next(request)
    response.headers["x-request-id"] = rid
    log.info("request", extra={"fields": {
        "request_id": rid, "method": request.method, "path": request.url.path,
        "status": response.status_code, "ms": round((time.perf_counter() - t0) * 1000, 1)}})
    return response
