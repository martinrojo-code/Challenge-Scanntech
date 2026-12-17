"""Testset: carga del set curado y generación sintética anclada a chunks.

La generación sintética complementa el set curado a mano:
* muestreo estratificado por capítulo y tipo de contenido (teoría / lab);
* un LLM escribe, a partir de UN chunk, la pregunta y su respuesta de referencia
  (así se conoce la sección fuente → métricas de recuperación sin costo extra);
* la salida queda con ``reviewed: false`` para revisión humana antes de usarla.
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

from pydantic import BaseModel, Field

from rag.clients import openai_client
from rag.config import Settings
from rag.generation.llm import OpenAILLM
from rag.ingestion.chunking import load_chunks

SYNTH_PROMPT = """\
You write evaluation questions for a RAG system over the textbook ISLP.
Given ONE excerpt, write a question that a student could ask and that is fully
answerable from this excerpt alone, plus a concise reference answer grounded
only in the excerpt. Avoid questions that mention "the excerpt" or "the text".
Question type: {qtype}. Language of question and answer: {lang}."""


class SyntheticQA(BaseModel):
    question: str
    reference: str = Field(description="Concise answer grounded only in the excerpt")
    good_excerpt: bool = Field(description="False if the excerpt is too fragmentary to ask a good question")


def load_testset(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def build_synthetic(s: Settings, out: Path, per_chapter: int = 4, seed: int = 7) -> int:
    llm = OpenAILLM(openai_client(s), s.openai_chat_model)
    rng = random.Random(seed)
    pool: dict[int, list] = defaultdict(list)
    for c in load_chunks(s.chunks_path("structural")):
        if c.chapter and c.chapter >= 2 and c.content_type in ("theory", "lab") and len(c.text) > 1200:
            pool[c.chapter].append(c)

    rows = []
    for _chapter, chunks in sorted(pool.items()):
        for c in rng.sample(chunks, min(per_chapter, len(chunks))):
            qtype = "code" if c.content_type == "lab" else rng.choice(["factual", "conceptual"])
            lang = rng.choice(["es", "en"])
            qa: SyntheticQA = llm.generate_structured(  # type: ignore[assignment]
                SYNTH_PROMPT.format(qtype=qtype, lang=lang), f"[{c.breadcrumb}]\n{c.text}", SyntheticQA).parsed
            if qa.good_excerpt:
                rows.append({"id": f"s{len(rows) + 1:03d}", "type": qtype, "lang": lang,
                             "question": qa.question, "reference": qa.reference,
                             "source_sections": c.section_ids, "source_chunk": c.chunk_id, "reviewed": False})
    out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    return len(rows)
