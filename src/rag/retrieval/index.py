"""Índices: ChromaDB (denso) + BM25 (léxico). Construcción y acceso de solo lectura."""

from __future__ import annotations

import logging
import time

import bm25s
import chromadb
import Stemmer

from rag.config import Settings
from rag.domain import Chunk
from rag.ingestion.chunking import load_chunks, save_chunks
from rag.retrieval.embeddings import OpenAIEmbedder

log = logging.getLogger(__name__)

_STEMMER = Stemmer.Stemmer("english")


def chroma_client(s: Settings, retries: int = 10) -> chromadb.ClientAPI:
    """PersistentClient embebido, o HttpClient contra el servidor (Docker) con reintentos."""
    if s.chroma_mode == "http":
        last: Exception | None = None
        for attempt in range(retries):
            try:
                client = chromadb.HttpClient(host=s.chroma_host, port=s.chroma_port)
                client.heartbeat()
                return client
            except Exception as e:  # noqa: BLE001 - el contenedor puede estar arrancando
                last = e
                time.sleep(min(2 ** attempt, 10))
        raise RuntimeError(f"No se pudo conectar a Chroma en {s.chroma_host}:{s.chroma_port}") from last
    s.chroma_path.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(s.chroma_path))


def bm25_tokenize(texts: list[str]):
    return bm25s.tokenize(texts, stopwords="en", stemmer=_STEMMER, show_progress=False)


def build_index(chunks: list[Chunk], embedder: OpenAIEmbedder, s: Settings, collection: str) -> None:
    """(Re)crea la colección de Chroma y el índice BM25 para un set de chunks."""
    t0 = time.perf_counter()
    client = chroma_client(s)
    try:
        client.delete_collection(collection)
    except Exception:  # noqa: BLE001 - no existía
        pass
    col = client.create_collection(
        collection,
        metadata={"hnsw:space": "cosine", "embedder": embedder.name},
        embedding_function=None,  # siempre pasamos nuestros propios vectores
    )
    vectors = embedder.embed_documents([c.embedding_text for c in chunks])
    for i in range(0, len(chunks), 256):
        batch = chunks[i:i + 256]
        col.add(ids=[c.chunk_id for c in batch], embeddings=vectors[i:i + 256].tolist(),
                documents=[c.text for c in batch], metadatas=[c.to_metadata() for c in batch])

    out_dir = s.index_dir / collection
    bm25 = bm25s.BM25()
    bm25.index(bm25_tokenize([c.bm25_text for c in chunks]), show_progress=False)
    bm25.save(str(out_dir / "bm25"))
    save_chunks(chunks, out_dir / "chunks.jsonl")  # mismo orden que el índice BM25
    log.info("índice '%s': %d chunks en %.1fs", collection, len(chunks), time.perf_counter() - t0)


class IndexHandle:
    """Acceso de solo lectura a un índice ya construido (Chroma + BM25 + chunks)."""

    def __init__(self, s: Settings, collection: str):
        out_dir = s.index_dir / collection
        if not (out_dir / "chunks.jsonl").exists():
            raise FileNotFoundError(f"Índice '{collection}' no construido (correr `rag build`)")
        self.name = collection
        self.chunks: list[Chunk] = load_chunks(out_dir / "chunks.jsonl")
        self.by_id = {c.chunk_id: c for c in self.chunks}
        self.bm25 = bm25s.BM25.load(str(out_dir / "bm25"))
        try:
            self.collection = chroma_client(s).get_collection(collection, embedding_function=None)
        except Exception as e:  # chromadb.errors.NotFoundError
            where = f"{s.chroma_host}:{s.chroma_port}" if s.chroma_mode == "http" else str(s.chroma_path)
            raise RuntimeError(
                f"La colección '{collection}' no existe en Chroma ({s.chroma_mode}: {where}). "
                "Con Docker: 'make ingest' (y CHROMA_MODE=http para usar la CLI desde el host). "
                "Sin Docker: 'make build'."
            ) from e
