"""Configuración centralizada. Todo se lee de variables de entorno / `.env`."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # --- Datos -------------------------------------------------------------
    pdf_path: Path = Path("docs/challenge/islp.pdf")
    processed_dir: Path = Path("data/processed")
    index_dir: Path = Path("data/indexes")

    # --- Chunking ----------------------------------------------------------
    chunking: Literal["structural", "fixed"] = "structural"
    chunk_target_tokens: int = 450
    chunk_max_tokens: int = 800
    chunk_overlap_tokens: int = 60

    # --- OpenAI ------------------------------------------------------------
    openai_api_key: SecretStr | None = None
    openai_chat_model: str = "gpt-5.6-sol"
    openai_judge_model: str = "gpt-5.6-luna"
    openai_embed_model: str = "text-embedding-3-large"
    openai_timeout_s: float = 60.0

    # --- Vector store (ChromaDB) ------------------------------------------
    chroma_mode: Literal["local", "http"] = "local"
    chroma_path: Path = Path("data/chroma")
    chroma_host: str = "localhost"
    chroma_port: int = 8001
    collection: str | None = None  # None → se deriva de chunking + modelo de embeddings

    # --- Recuperación ------------------------------------------------------
    retrieval_mode: Literal["hybrid", "dense", "bm25"] = "hybrid"
    k_dense: int = 30
    k_bm25: int = 30
    rrf_k: int = 60
    top_k: int = 6

    # --- Reranker (opcional, en la nube) -----------------------------------
    reranker: Literal["none", "bedrock"] = "none"
    rerank_candidates: int = 20      # solo los mejores N de RRF pasan al reranker
    # Con reranker: si el mejor score queda por debajo, se responde "no está en el libro"
    # sin llamar al LLM.
    min_rerank_score: float = 0.02
    aws_region: str = "us-west-2"
    bedrock_rerank_model_id: str = "cohere.rerank-v3-5:0"

    log_level: str = "INFO"

    # --- Derivados ---------------------------------------------------------
    def collection_for(self, strategy: str | None = None) -> str:
        return f"islp__{strategy or self.chunking}__{self.openai_embed_model}"

    @property
    def active_collection(self) -> str:
        return self.collection or self.collection_for()

    @property
    def sections_path(self) -> Path:
        return self.processed_dir / "sections.jsonl"

    def chunks_path(self, strategy: str | None = None) -> Path:
        return self.processed_dir / f"chunks_{strategy or self.chunking}.jsonl"

    @property
    def bedrock_rerank_model_arn(self) -> str:
        return f"arn:aws:bedrock:{self.aws_region}::foundation-model/{self.bedrock_rerank_model_id}"

    def require_openai_key(self) -> str:
        if not self.openai_api_key or not self.openai_api_key.get_secret_value():
            raise RuntimeError("Falta OPENAI_API_KEY (completar el archivo .env)")
        return self.openai_api_key.get_secret_value()


@lru_cache
def get_settings() -> Settings:
    return Settings()
