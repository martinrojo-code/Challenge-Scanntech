"""Rerankers: ninguno (orden RRF) o Rerank API de AWS Bedrock (Cohere Rerank 3.5)."""

from __future__ import annotations

from typing import Protocol

from rag.clients import bedrock_agent_runtime
from rag.config import Settings
from rag.domain import Candidate


class Reranker(Protocol):
    name: str

    def rerank(self, query: str, candidates: list[Candidate], top_n: int) -> list[Candidate]: ...


class NoopReranker:
    name = "none"

    def rerank(self, query: str, candidates: list[Candidate], top_n: int) -> list[Candidate]:
        return candidates[:top_n]


class BedrockReranker:
    """Requiere credenciales AWS y permisos ``bedrock:Rerank`` + ``bedrock:InvokeModel``."""

    MAX_DOC_CHARS = 16_000  # ~4k tokens: límite por documento de Cohere Rerank

    def __init__(self, client, model_arn: str):
        self.client = client
        self.model_arn = model_arn
        self.name = model_arn.rsplit("/", 1)[-1]
        self._cache: dict[tuple[str, tuple[str, ...]], list[tuple[int, float]]] = {}

    def rerank(self, query: str, candidates: list[Candidate], top_n: int) -> list[Candidate]:
        if not candidates:
            return []
        key = (query, tuple(c.chunk.chunk_id for c in candidates))
        if key not in self._cache:  # no pagar dos veces la misma consulta (ablaciones)
            resp = self.client.rerank(
                queries=[{"type": "TEXT", "textQuery": {"text": query}}],
                sources=[{"type": "INLINE", "inlineDocumentSource": {
                    "type": "TEXT", "textDocument": {"text": c.chunk.embedding_text[: self.MAX_DOC_CHARS]}}}
                    for c in candidates],
                rerankingConfiguration={
                    "type": "BEDROCK_RERANKING_MODEL",
                    "bedrockRerankingConfiguration": {
                        "numberOfResults": min(top_n, len(candidates)),
                        "modelConfiguration": {"modelArn": self.model_arn},
                    },
                },
            )
            self._cache[key] = [(r["index"], float(r["relevanceScore"])) for r in resp["results"]]
        out = []
        for idx, score in self._cache[key][:top_n]:
            candidates[idx].score = score
            out.append(candidates[idx])
        return out


def build_reranker(s: Settings, kind: str | None = None) -> Reranker:
    if (kind or s.reranker) == "bedrock":
        return BedrockReranker(bedrock_agent_runtime(s), s.bedrock_rerank_model_arn)
    return NoopReranker()
