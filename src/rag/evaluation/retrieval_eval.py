"""Ablación de recuperación (sin LLM generador): chunking × modo × reranker.

Métricas a nivel de sección (Hit@k, MRR@10, Precision@6) sobre las preguntas con fuente
conocida. Con reranker, además, la distribución de scores de las preguntas fuera de alcance
para calibrar el umbral de abstención.
"""

from __future__ import annotations

import copy
import csv
import json
import time
from pathlib import Path

from rag.clients import openai_client
from rag.config import Settings
from rag.evaluation.metrics import mean, retrieval_metrics
from rag.evaluation.testset import load_testset
from rag.retrieval.embeddings import OpenAIEmbedder
from rag.retrieval.hybrid import HybridRetriever
from rag.retrieval.index import IndexHandle
from rag.retrieval.rerankers import build_reranker


class PrecomputedQueries:
    """Embeddings de todas las preguntas en una sola llamada batch, reutilizados en cada config."""

    def __init__(self, embedder: OpenAIEmbedder, questions: list[str]):
        self.name = embedder.name
        self._vectors = dict(zip(questions, embedder.embed_documents(questions), strict=True))

    def embed_query(self, text: str):
        return self._vectors[text]


def run(s: Settings, testset: Path, rerankers: list[str], out_dir: Path) -> list[dict]:
    tests = load_testset(testset)
    in_scope = [t for t in tests if t["source_sections"]]
    oos = [t for t in tests if not t["source_sections"]]
    embedder = PrecomputedQueries(OpenAIEmbedder(openai_client(s), s.openai_embed_model),
                                  [t["question"] for t in tests])
    rr = {name: build_reranker(s, name) for name in rerankers}

    summary, per_question, abstention = [], [], []
    for strategy in ("fixed", "structural"):
        index = IndexHandle(s, s.collection_for(strategy))
        for mode in ("dense", "bm25", "hybrid"):
            retriever = HybridRetriever(index, embedder, mode, s.k_dense, s.k_bm25, s.rrf_k)
            cands = {t["id"]: retriever.retrieve(t["question"]) for t in tests}
            for rname, reranker in rr.items():
                if rname != "none" and mode != "hybrid":
                    continue  # el reranker se evalúa sobre el mejor recuperador
                config = f"{strategy}|{mode}|{rname}"
                rows, t0 = [], time.perf_counter()
                for t in tests:
                    pool = copy.deepcopy(cands[t["id"]])
                    if rname != "none":
                        pool = pool[: s.rerank_candidates]
                    ranked = reranker.rerank(t["question"], pool, 10)
                    if rname != "none":
                        abstention.append({"config": config, "id": t["id"], "in_scope": bool(t["source_sections"]),
                                           "top_score": ranked[0].score if ranked else 0.0})
                    if not t["source_sections"]:
                        continue
                    m = retrieval_metrics(ranked, set(t["source_sections"]))
                    rows.append(m)
                    per_question.append({"config": config, "id": t["id"], "type": t["type"], "lang": t["lang"],
                                         **m, "top1": ranked[0].chunk.chunk_id})
                row = {"config": config, "chunking": strategy, "mode": mode, "reranker": rname,
                       **{k: round(mean(rows, k), 3) for k in rows[0]},
                       "ms_per_query": round((time.perf_counter() - t0) * 1000 / len(tests), 1)}
                summary.append(row)
                print(json.dumps(row))

    out_dir.mkdir(parents=True, exist_ok=True)
    for name, data in (("retrieval_summary", summary), ("retrieval_per_question", per_question),
                       ("abstention_scores", abstention)):
        if data:
            with (out_dir / f"{name}.csv").open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(data[0]))
                w.writeheader()
                w.writerows(data)
    for rname in rr:
        if rname != "none":
            _calibration(abstention, f"structural|hybrid|{rname}", s.min_rerank_score, len(oos))
    return summary


def _calibration(abstention: list[dict], config: str, current: float, n_oos: int) -> None:
    ins = sorted(a["top_score"] for a in abstention if a["config"] == config and a["in_scope"])
    out = sorted(a["top_score"] for a in abstention if a["config"] == config and not a["in_scope"])
    if ins and out:
        print(f"[{config}] top-score dentro del libro: min={ins[0]:.3f} p10={ins[len(ins) // 10]:.3f} | "
              f"fuera de alcance (n={n_oos}): max={out[-1]:.3f} → MIN_RERANK_SCORE={current}")
