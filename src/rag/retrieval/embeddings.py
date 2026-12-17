"""Embeddings con la API de OpenAI."""

from __future__ import annotations

import numpy as np
from openai import OpenAI

# text-embedding-3-*: hasta 2048 entradas y ~300k tokens por request; 128 deja margen.
_BATCH = 128


class OpenAIEmbedder:
    def __init__(self, client: OpenAI, model: str):
        self.client = client
        self.name = model

    def _embed(self, texts: list[str]) -> np.ndarray:
        vectors: list[list[float]] = []
        for i in range(0, len(texts), _BATCH):
            resp = self.client.embeddings.create(model=self.name, input=texts[i:i + _BATCH])
            vectors.extend(d.embedding for d in sorted(resp.data, key=lambda d: d.index))
        arr = np.asarray(vectors, dtype=np.float32)
        return arr / np.linalg.norm(arr, axis=1, keepdims=True)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self._embed(texts)

    def embed_query(self, text: str) -> np.ndarray:
        return self._embed([text])[0]
