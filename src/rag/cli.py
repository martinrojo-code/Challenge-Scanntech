"""CLI del proyecto.

    rag ingest                       PDF → data/processed/sections.jsonl
    rag index [--strategies ...]     chunks → embeddings (OpenAI) → Chroma + BM25
    rag build                        ingest + index
    rag push --host H --port P       copia el Chroma local a un servidor Chroma (Docker)
    rag search "pregunta"            solo recuperación
    rag ask "pregunta"               respuesta con citas
    rag eval retrieval|ragas|testset evaluación
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from rag.config import Settings, get_settings

TESTSET = Path("eval/data/testset_curated.jsonl")
RESULTS = Path("eval/results")


def cmd_ingest(s: Settings, _: argparse.Namespace) -> None:
    from rag.ingestion.pdf_parser import run

    run(s.pdf_path, s.sections_path)


def cmd_index(s: Settings, a: argparse.Namespace) -> None:
    from rag.clients import openai_client
    from rag.ingestion.chunking import chunk_fixed, chunk_structural, save_chunks
    from rag.ingestion.pdf_parser import load_sections
    from rag.retrieval.embeddings import OpenAIEmbedder
    from rag.retrieval.index import build_index

    sections = load_sections(s.sections_path)
    embedder = OpenAIEmbedder(openai_client(s), s.openai_embed_model)
    for strategy in a.strategies:
        chunks = (chunk_structural(sections, s.chunk_target_tokens, s.chunk_max_tokens, s.chunk_overlap_tokens)
                  if strategy == "structural" else chunk_fixed(sections, 500, s.chunk_overlap_tokens))
        save_chunks(chunks, s.chunks_path(strategy))
        build_index(chunks, embedder, s, s.collection_for(strategy))


def cmd_push(s: Settings, a: argparse.Namespace) -> None:
    """Copia colecciones (con sus vectores) del Chroma embebido a un servidor, sin re-embeber."""
    from rag.retrieval.index import chroma_client

    src = chroma_client(s.model_copy(update={"chroma_mode": "local"}))
    dst = chroma_client(s.model_copy(update={"chroma_mode": "http", "chroma_host": a.host, "chroma_port": a.port}))
    for col in src.list_collections():
        data = col.get(include=["embeddings", "documents", "metadatas"])
        try:
            dst.delete_collection(col.name)
        except Exception:  # noqa: BLE001 - no existía
            pass
        target = dst.create_collection(col.name, metadata=col.metadata, embedding_function=None)
        for i in range(0, len(data["ids"]), 256):
            target.add(ids=data["ids"][i:i + 256], embeddings=data["embeddings"][i:i + 256],
                       documents=data["documents"][i:i + 256], metadatas=data["metadatas"][i:i + 256])
        print(f"{col.name}: {target.count()} chunks → {a.host}:{a.port}")


def cmd_search(s: Settings, a: argparse.Namespace) -> None:
    from rag.pipeline import RAGPipeline

    for c in RAGPipeline.from_settings(s).search(a.question, a.top_k):
        print(f"{c.score:.3f}  {c.chunk.chunk_id:28s} p.{c.chunk.page_start}  {c.chunk.breadcrumb}")


def cmd_ask(s: Settings, a: argparse.Namespace) -> None:
    from rag.pipeline import RAGPipeline

    r = RAGPipeline.from_settings(s).ask(a.question, a.top_k)
    print(r.answer, "\n")
    print(json.dumps({"citations": r.citations, "timings_ms": r.timings_ms, "usage": r.usage},
                     indent=2, ensure_ascii=False))


def cmd_eval(s: Settings, a: argparse.Namespace) -> None:
    if a.kind == "retrieval":
        from rag.evaluation.retrieval_eval import run

        run(s, a.testset, a.rerankers, RESULTS)
    elif a.kind == "ragas":
        from rag.evaluation.ragas_eval import run

        print(json.dumps(run(s, a.testset, a.name, RESULTS), indent=2, ensure_ascii=False))
    else:
        from rag.evaluation.testset import build_synthetic

        out = Path("eval/data/testset_synthetic.jsonl")
        print(f"{build_synthetic(s, out, a.per_chapter)} preguntas → {out} (revisar a mano antes de usar)")


def main() -> None:
    parser = argparse.ArgumentParser(prog="rag", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("ingest")
    for name in ("index", "build"):
        p = sub.add_parser(name)
        p.add_argument("--strategies", nargs="+", default=["structural", "fixed"], choices=["structural", "fixed"])
    p = sub.add_parser("push")
    p.add_argument("--host", default="localhost")
    p.add_argument("--port", type=int, default=8001)
    for name in ("search", "ask"):
        p = sub.add_parser(name)
        p.add_argument("question")
        p.add_argument("--top-k", type=int, default=None)
    p = sub.add_parser("eval")
    p.add_argument("kind", choices=["retrieval", "ragas", "testset"])
    p.add_argument("--testset", type=Path, default=TESTSET)
    p.add_argument("--rerankers", nargs="+", default=["none"], choices=["none", "bedrock"])
    p.add_argument("--name", default="default", help="nombre de la corrida RAGAS")
    p.add_argument("--per-chapter", type=int, default=4)
    a = parser.parse_args()

    s = get_settings()
    logging.basicConfig(level=s.log_level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    for noisy in ("httpx", "httpx2", "httpcore"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    if a.cmd == "build":
        cmd_ingest(s, a)
        cmd_index(s, a)
        return
    {"ingest": cmd_ingest, "index": cmd_index, "push": cmd_push, "search": cmd_search,
     "ask": cmd_ask, "eval": cmd_eval}[a.cmd](s, a)


if __name__ == "__main__":
    main()
