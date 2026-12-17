"""Endpoints: operación (/health, /ready, /config) y RAG (/search, /ask)."""

from __future__ import annotations

import logging
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.concurrency import run_in_threadpool

from rag.api.schemas import AskRequest, AskResponse, Context, SearchRequest, SearchResponse
from rag.config import get_settings
from rag.domain import Candidate
from rag.pipeline import RAGPipeline

log = logging.getLogger("rag.api")
router = APIRouter()


def get_pipeline(request: Request) -> RAGPipeline:
    pipe = request.app.state.pipeline
    if pipe is None:
        raise HTTPException(503, f"Servicio no disponible: {request.app.state.startup_error}")
    return pipe


Pipeline = Annotated[RAGPipeline, Depends(get_pipeline)]


def to_context(c: Candidate) -> Context:
    ch = c.chunk
    return Context(chunk_id=ch.chunk_id, section=ch.breadcrumb, page_start=ch.page_start,
                   page_end=ch.page_end, content_type=ch.content_type, score=round(c.score, 4),
                   text=ch.text)


@router.get("/health", tags=["ops"])
def health() -> dict:
    return {"status": "ok"}


@router.get("/ready", tags=["ops"])
def ready(pipe: Pipeline) -> dict:
    return {"status": "ready", "collection": pipe.index_name, "chunks": pipe.n_chunks}


@router.get("/config", tags=["ops"])
def config() -> dict:
    s = get_settings()
    return {"collection": s.active_collection, "embed_model": s.openai_embed_model,
            "chat_model": s.openai_chat_model, "retrieval_mode": s.retrieval_mode,
            "reranker": s.reranker, "top_k": s.top_k}


@router.post("/search", response_model=SearchResponse, tags=["rag"])
async def search(req: SearchRequest, pipe: Pipeline) -> SearchResponse:
    timings: dict[str, float] = {}
    filters = req.filters.to_dict() if req.filters else None
    results = await run_in_threadpool(pipe.search, req.question, req.top_k, filters, timings)
    return SearchResponse(results=[to_context(c) for c in results], timings_ms=timings)


@router.post("/ask", response_model=AskResponse, tags=["rag"])
async def ask(req: AskRequest, pipe: Pipeline) -> AskResponse:
    filters = req.filters.to_dict() if req.filters else None
    try:
        r = await run_in_threadpool(pipe.ask, req.question, req.top_k, filters)
    except Exception as e:  # noqa: BLE001 - error del proveedor (OpenAI / Bedrock)
        log.exception("fallo en /ask")
        raise HTTPException(502, f"Error del proveedor: {type(e).__name__}") from e
    return AskResponse(
        answer=r.answer, answerable=r.answerable, citations=r.citations,  # type: ignore[arg-type]
        contexts=[to_context(c) for c in r.contexts] if req.include_contexts else None,
        timings_ms=r.timings_ms, usage=r.usage,
    )
