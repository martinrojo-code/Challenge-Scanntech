"""Cliente LLM: OpenAI Responses API con structured outputs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, TypeVar

from openai import OpenAI
from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


@dataclass
class LLMResult:
    parsed: BaseModel
    input_tokens: int
    output_tokens: int
    model: str


class LLMClient(Protocol):
    model: str

    def generate_structured(self, system: str, user: str, schema: type[T]) -> LLMResult: ...


class OpenAILLM:
    """El JSON schema estricto se deriva del modelo Pydantic (``text_format``)."""

    def __init__(self, client: OpenAI, model: str):
        self.client = client
        self.model = model

    def generate_structured(self, system: str, user: str, schema: type[T]) -> LLMResult:
        resp = self.client.responses.parse(model=self.model, instructions=system, input=user,
                                           text_format=schema)
        if resp.output_parsed is None:
            raise RuntimeError(f"El modelo no devolvió una salida válida (status={resp.status})")
        usage = resp.usage
        return LLMResult(parsed=resp.output_parsed,
                         input_tokens=getattr(usage, "input_tokens", 0) or 0,
                         output_tokens=getattr(usage, "output_tokens", 0) or 0,
                         model=self.model)
