"""Tipos de dominio compartidos entre ingesta, recuperación, generación y API."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Chunk:
    chunk_id: str
    section_ids: list[str]
    breadcrumb: str
    chapter: int | None
    content_type: str
    page_start: int          # páginas impresas del libro
    page_end: int
    key_terms: list[str]
    text: str
    has_code: bool
    has_formula: bool

    @property
    def header(self) -> str:
        return f"[{self.breadcrumb}]"

    @property
    def embedding_text(self) -> str:
        return f"{self.header}\n{self.text}"

    @property
    def bm25_text(self) -> str:
        return f"{self.embedding_text}\n{' '.join(self.key_terms)}"

    def to_metadata(self) -> dict:
        """Metadatos planos para Chroma (solo escalares)."""
        return {
            "section_ids": "|".join(self.section_ids),
            "breadcrumb": self.breadcrumb,
            "chapter": self.chapter if self.chapter is not None else -1,
            "content_type": self.content_type,
            "page_start": self.page_start,
            "page_end": self.page_end,
            "key_terms": "|".join(self.key_terms),
            "has_code": self.has_code,
            "has_formula": self.has_formula,
        }


@dataclass
class Candidate:
    """Un chunk recuperado con el score de la última etapa (RRF o reranker)."""

    chunk: Chunk
    score: float
    ranks: dict[str, int] = field(default_factory=dict)
