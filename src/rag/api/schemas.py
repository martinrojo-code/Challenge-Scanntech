from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class Filters(BaseModel):
    content_type: Literal["theory", "lab", "exercise", "front"] | None = None
    chapter: int | None = Field(default=None, ge=1, le=13)

    def to_dict(self) -> dict | None:
        d = self.model_dump(exclude_none=True)
        return d or None


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000,
                          examples=["¿Por qué el lasso puede dejar coeficientes exactamente en cero?"])
    top_k: int | None = Field(default=None, ge=1, le=20)
    filters: Filters | None = None
    include_contexts: bool = False


class SearchRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=20)
    filters: Filters | None = None


class Citation(BaseModel):
    id: int
    chunk_id: str
    section: str
    page_start: int
    page_end: int


class Context(BaseModel):
    chunk_id: str
    section: str
    page_start: int
    page_end: int
    content_type: str
    score: float
    text: str


class AskResponse(BaseModel):
    answer: str
    answerable: bool
    citations: list[Citation]
    contexts: list[Context] | None = None
    timings_ms: dict[str, float]
    usage: dict[str, int | str]


class SearchResponse(BaseModel):
    results: list[Context]
    timings_ms: dict[str, float]
