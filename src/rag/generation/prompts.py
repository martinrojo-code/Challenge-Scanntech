"""Prompt del sistema, formato del contexto, esquema de respuesta y mapeo de citas."""

from __future__ import annotations

from pydantic import BaseModel, Field

from rag.domain import Candidate

SYSTEM_PROMPT = """\
You are a teaching assistant that answers questions about the textbook \
"An Introduction to Statistical Learning with Applications in Python" (ISLP).

Rules:
1. Use ONLY the information inside the <sources> block. Do not add facts from \
your own knowledge, even if you know them.
2. If the sources do not contain the answer, set "answerable" to false and say \
briefly, in the user's language, that the book excerpts do not cover it.
3. Support every claim with citations like [1] or [2][3], where the number is \
the source id. List the ids you used in "cited_sources".
4. Answer in the same language as the question (questions may be in Spanish \
or English; the sources are in English). Keep technical terms recognizable \
(e.g. "lasso", "bootstrap").
5. Write formulas in LaTeX ($...$) using the book's notation. Formulas in the \
sources may be garbled by PDF extraction: reconstruct them only when the \
surrounding text makes the meaning unambiguous.
6. For questions about code, quote the relevant snippet from the labs as-is \
in a fenced code block.
7. Be concise and precise: lead with the direct answer, then the supporting \
explanation. No preamble."""


class GeneratedAnswer(BaseModel):
    answer: str = Field(description="Answer in the user's language, with [n] citations.")
    answerable: bool = Field(description="False if the sources do not contain the answer.")
    cited_sources: list[int] = Field(description="Ids of the sources actually used.")


def format_sources(candidates: list[Candidate]) -> str:
    parts = []
    for i, c in enumerate(candidates, start=1):
        ch = c.chunk
        pages = f"{ch.page_start}" if ch.page_start == ch.page_end else f"{ch.page_start}-{ch.page_end}"
        parts.append(
            f'<source id="{i}" section="{ch.breadcrumb}" pages="{pages}" type="{ch.content_type}">\n'
            f"{ch.text}\n</source>"
        )
    return "<sources>\n" + "\n\n".join(parts) + "\n</sources>"


def build_user_prompt(question: str, candidates: list[Candidate]) -> str:
    return f"{format_sources(candidates)}\n\n<question>\n{question}\n</question>"


def citations_from(answer: GeneratedAnswer, candidates: list[Candidate]) -> list[dict]:
    """Mapea los ids citados por el modelo a metadatos de la fuente (ignora ids inválidos)."""
    out, seen = [], set()
    for i in answer.cited_sources:
        if 1 <= i <= len(candidates) and i not in seen:
            seen.add(i)
            ch = candidates[i - 1].chunk
            out.append({
                "id": i,
                "chunk_id": ch.chunk_id,
                "section": ch.breadcrumb,
                "page_start": ch.page_start,
                "page_end": ch.page_end,
            })
    return out
