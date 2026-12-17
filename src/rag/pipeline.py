"""Pipeline RAG: recuperar → (rerankear) → generar. Lo usan la CLI, la API y la evaluación."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

from rag.clients import openai_client
from rag.config import Settings
from rag.domain import Candidate
from rag.generation.llm import LLMClient, OpenAILLM
from rag.generation.prompts import SYSTEM_PROMPT, GeneratedAnswer, build_user_prompt, citations_from
from rag.retrieval.embeddings import OpenAIEmbedder
from rag.retrieval.hybrid import HybridRetriever
from rag.retrieval.index import IndexHandle
from rag.retrieval.rerankers import Reranker, build_reranker

log = logging.getLogger(__name__)

NOT_FOUND_MSG = {
    "es": "No encontré información sobre eso en el libro.",
    "en": "I couldn't find information about that in the book.",
}


@dataclass
class AskResult:
    answer: str
    answerable: bool
    citations: list[dict]
    contexts: list[Candidate]
    timings_ms: dict[str, float] = field(default_factory=dict)
    usage: dict[str, int | str] = field(default_factory=dict)


def guess_lang(text: str) -> str:
    t = f" {text.lower()} "
    markers = ("¿", " qué ", " cómo ", " cuál ", " por qué ", " es ", " el ", " la ", " los ", " para ", " una ")
    return "es" if sum(m in t for m in markers) >= 2 else "en"


class RAGPipeline:
    def __init__(self, settings: Settings, retriever: HybridRetriever, reranker: Reranker, llm: LLMClient,
                 index_name: str = "", n_chunks: int = 0):
        self.s = settings
        self.retriever = retriever
        self.reranker = reranker
        self.llm = llm
        self.index_name = index_name
        self.n_chunks = n_chunks

    @classmethod
    def from_settings(cls, s: Settings, collection: str | None = None) -> RAGPipeline:
        client = openai_client(s)
        index = IndexHandle(s, collection or s.active_collection)
        embedder = OpenAIEmbedder(client, s.openai_embed_model)
        retriever = HybridRetriever(index, embedder, s.retrieval_mode, s.k_dense, s.k_bm25, s.rrf_k)
        return cls(s, retriever, build_reranker(s), OpenAILLM(client, s.openai_chat_model),
                   index.name, len(index.chunks))

    def search(self, question: str, top_k: int | None = None, filters: dict | None = None,
               timings: dict | None = None) -> list[Candidate]:
        top_k = top_k or self.s.top_k
        t0 = time.perf_counter()
        cands = self.retriever.retrieve(question, filters)
        t1 = time.perf_counter()
        if self.reranker.name != "none":
            cands = cands[: self.s.rerank_candidates]
        ranked = self.reranker.rerank(question, cands, top_k)
        if timings is not None:
            timings["retrieve"] = round((t1 - t0) * 1000, 1)
            timings["rerank"] = round((time.perf_counter() - t1) * 1000, 1)
        return ranked

    def ask(self, question: str, top_k: int | None = None, filters: dict | None = None) -> AskResult:
        timings: dict[str, float] = {}
        contexts = self.search(question, top_k, filters, timings)

        # Guardrail (solo con reranker, cuyo score es una relevancia calibrada): si ni el mejor
        # candidato es relevante, se responde sin gastar una llamada al LLM.
        low_relevance = self.reranker.name != "none" and contexts and contexts[0].score < self.s.min_rerank_score
        if not contexts or low_relevance:
            return AskResult(NOT_FOUND_MSG[guess_lang(question)], False, [], contexts, timings,
                             {"guardrail": "low_relevance"})

        t0 = time.perf_counter()
        res = self.llm.generate_structured(SYSTEM_PROMPT, build_user_prompt(question, contexts), GeneratedAnswer)
        timings["generate"] = round((time.perf_counter() - t0) * 1000, 1)
        ans: GeneratedAnswer = res.parsed  # type: ignore[assignment]
        return AskResult(
            answer=ans.answer,
            answerable=ans.answerable,
            citations=citations_from(ans, contexts) if ans.answerable else [],
            contexts=contexts,
            timings_ms=timings,
            usage={"model": res.model, "input_tokens": res.input_tokens, "output_tokens": res.output_tokens},
        )
