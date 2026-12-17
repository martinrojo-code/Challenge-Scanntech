"""Evaluación end-to-end con RAGAS.

1. Corre ``RAGPipeline.ask`` (lo mismo que sirve la API) sobre el testset.
2. Puntúa con RAGAS: Faithfulness, Answer Relevancy, Context Precision y Context Recall,
   con un juez OpenAI distinto del modelo generador.
3. Mide abstención: aciertos en preguntas fuera de alcance y falsas abstenciones.
"""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path

from rag.clients import async_openai_client
from rag.config import Settings
from rag.evaluation.testset import load_testset
from rag.pipeline import RAGPipeline

log = logging.getLogger(__name__)

# El juez es un modelo de razonamiento: con el default de RAGAS (1024 tokens) Faithfulness se trunca
# (reasoning + lista de afirmaciones) y la métrica falla en silencio.
JUDGE_MAX_TOKENS = 16_000

METRICS = ("faithfulness", "answer_relevancy", "context_precision", "context_recall")


def answer_all(s: Settings, tests: list[dict]) -> list[dict]:
    pipe = RAGPipeline.from_settings(s)
    rows = []
    for i, t in enumerate(tests, 1):
        r = pipe.ask(t["question"])
        rows.append({**t, "response": r.answer, "answerable": r.answerable,
                     "retrieved_contexts": [c.chunk.text for c in r.contexts],
                     "retrieved_ids": [c.chunk.chunk_id for c in r.contexts],
                     "citations": r.citations, "timings_ms": r.timings_ms, "usage": r.usage})
        print(f"[{i}/{len(tests)}] {t['id']} answerable={r.answerable} {r.timings_ms}")
    return rows


async def score(s: Settings, rows: list[dict], concurrency: int = 4) -> list[dict]:
    from ragas.embeddings import OpenAIEmbeddings
    from ragas.llms import llm_factory
    from ragas.metrics.collections import (AnswerRelevancy, ContextPrecisionWithReference, ContextRecall,
                                           Faithfulness)

    client = async_openai_client(s)
    llm = llm_factory(s.openai_judge_model, client=client, max_tokens=JUDGE_MAX_TOKENS)
    emb = OpenAIEmbeddings(client=client, model="text-embedding-3-small")
    faith, relev = Faithfulness(llm=llm), AnswerRelevancy(llm=llm, embeddings=emb)
    cprec, crec = ContextPrecisionWithReference(llm=llm), ContextRecall(llm=llm)
    sem = asyncio.Semaphore(concurrency)

    async def one(r: dict) -> dict:
        async with sem:
            q, a, ctx, ref = r["question"], r["response"], r["retrieved_contexts"], r["reference"]
            res = await asyncio.gather(
                faith.ascore(user_input=q, response=a, retrieved_contexts=ctx),
                relev.ascore(user_input=q, response=a),
                cprec.ascore(user_input=q, reference=ref, retrieved_contexts=ctx),
                crec.ascore(user_input=q, retrieved_contexts=ctx, reference=ref),
                return_exceptions=True,
            )
            out = {}
            for m, v in zip(METRICS, res):
                if isinstance(v, Exception):
                    log.warning("%s: %s falló: %s: %s", r["id"], m, type(v).__name__, str(v)[:200])
                    out[m] = None
                else:
                    out[m] = float(v.value)
            return out

    scores = await asyncio.gather(*(one(r) for r in rows))
    return [{**r, **sc} for r, sc in zip(rows, scores, strict=True)]


def _avg(rows: list[dict], key: str) -> float | None:
    vals = [r[key] for r in rows if r.get(key) is not None]
    return round(sum(vals) / len(vals), 3) if vals else None


def run(s: Settings, testset: Path, name: str, out_dir: Path) -> dict:
    answers = answer_all(s, load_testset(testset))
    in_scope = [r for r in answers if r["source_sections"]]
    oos = [r for r in answers if not r["source_sections"]]
    scored = asyncio.run(score(s, in_scope))

    summary = {
        "name": name,
        "n_in_scope": len(in_scope),
        "n_scored": {m: sum(r[m] is not None for r in scored) for m in METRICS},
        **{m: _avg(scored, m) for m in METRICS},
        "abstention_accuracy_oos": round(sum(not r["answerable"] for r in oos) / max(1, len(oos)), 3),
        "false_abstention_rate": round(sum(not r["answerable"] for r in in_scope) / max(1, len(in_scope)), 3),
        "by_type": {t: {m: _avg([r for r in scored if r["type"] == t], m) for m in METRICS}
                    for t in sorted({r["type"] for r in scored})},
        "by_lang": {lg: {m: _avg([r for r in scored if r["lang"] == lg], m) for m in METRICS}
                    for lg in ("es", "en")},
        "avg_latency_ms": {k: _avg([r["timings_ms"] for r in answers], k) for k in ("retrieve", "rerank", "generate")},
        "avg_tokens": {k: _avg([r["usage"] for r in answers], k) for k in ("input_tokens", "output_tokens")},
        "config": {"chat_model": s.openai_chat_model, "judge_model": s.openai_judge_model,
                   "embed_model": s.openai_embed_model, "collection": s.active_collection,
                   "retrieval_mode": s.retrieval_mode, "reranker": s.reranker, "top_k": s.top_k},
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / f"ragas_{name}.jsonl").open("w", encoding="utf-8") as f:
        for r in scored + oos:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (out_dir / f"ragas_{name}_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary
