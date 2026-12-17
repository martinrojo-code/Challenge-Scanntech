"""Métricas de recuperación a nivel de sección (comparables entre estrategias de chunking)."""

from __future__ import annotations

from rag.domain import Candidate


def is_relevant(c: Candidate, gold_sections: set[str]) -> bool:
    """Relevancia a nivel de sección: comparable entre estrategias de chunking."""
    return bool(gold_sections.intersection(c.chunk.section_ids))


def retrieval_metrics(ranked: list[Candidate], gold_sections: set[str], ks: tuple[int, ...] = (1, 3, 6)) -> dict:
    rel = [is_relevant(c, gold_sections) for c in ranked]
    first = next((i for i, r in enumerate(rel, start=1) if r), None)
    out = {f"hit@{k}": float(any(rel[:k])) for k in ks}
    out["mrr@10"] = 1.0 / first if first and first <= 10 else 0.0
    # precisión de contexto "dura": fracción de los top-6 que son de una sección relevante
    out["precision@6"] = sum(rel[:6]) / max(1, min(6, len(rel)))
    return out


def mean(rows: list[dict], key: str) -> float:
    vals = [r[key] for r in rows if key in r]
    return sum(vals) / len(vals) if vals else float("nan")
