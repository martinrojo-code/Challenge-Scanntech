"""Recuperación híbrida: denso (Chroma) + BM25, fusionados con Reciprocal Rank Fusion."""

from __future__ import annotations

from rag.domain import Candidate, Chunk
from rag.retrieval.embeddings import OpenAIEmbedder
from rag.retrieval.index import IndexHandle, bm25_tokenize


def rrf_fuse(rankings: dict[str, list[str]], k: int = 60) -> list[tuple[str, float, dict[str, int]]]:
    """RRF: score(d) = Σ 1 / (k + rank_i(d)). Robusto a escalas de score distintas."""
    scores: dict[str, float] = {}
    ranks: dict[str, dict[str, int]] = {}
    for name, ids in rankings.items():
        for r, doc_id in enumerate(ids, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + r)
            ranks.setdefault(doc_id, {})[name] = r
    return sorted(((d, s, ranks[d]) for d, s in scores.items()), key=lambda x: -x[1])


def _matches(chunk: Chunk, filters: dict | None) -> bool:
    if not filters:
        return True
    meta = chunk.to_metadata()
    return all(meta.get(k) == v for k, v in filters.items())


def _chroma_where(filters: dict | None) -> dict | None:
    if not filters:
        return None
    return filters if len(filters) == 1 else {"$and": [{k: v} for k, v in filters.items()]}


class HybridRetriever:
    def __init__(self, index: IndexHandle, embedder: OpenAIEmbedder, mode: str = "hybrid",
                 k_dense: int = 30, k_bm25: int = 30, rrf_k: int = 60):
        self.index, self.embedder, self.mode = index, embedder, mode
        self.k_dense, self.k_bm25, self.rrf_k = k_dense, k_bm25, rrf_k

    def dense(self, query: str, k: int, filters: dict | None = None) -> list[str]:
        q = self.embedder.embed_query(query)
        res = self.index.collection.query(query_embeddings=[q.tolist()], n_results=k,
                                          where=_chroma_where(filters), include=[])
        return res["ids"][0]

    def lexical(self, query: str, k: int, filters: dict | None = None) -> list[str]:
        n = min(len(self.index.chunks), k * 3 if filters else k)
        docs, _ = self.index.bm25.retrieve(bm25_tokenize([query]), k=n, show_progress=False)
        ids = [self.index.chunks[int(i)].chunk_id for i in docs[0]]
        return [i for i in ids if _matches(self.index.by_id[i], filters)][:k]

    def retrieve(self, query: str, filters: dict | None = None) -> list[Candidate]:
        rankings: dict[str, list[str]] = {}
        if self.mode in ("hybrid", "dense"):
            rankings["dense"] = self.dense(query, self.k_dense, filters)
        if self.mode in ("hybrid", "bm25"):
            rankings["bm25"] = self.lexical(query, self.k_bm25, filters)
        return [Candidate(self.index.by_id[d], s, r) for d, s, r in rrf_fuse(rankings, self.rrf_k)]
