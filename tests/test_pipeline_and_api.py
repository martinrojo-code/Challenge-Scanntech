from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from rag.api.app import app
from rag.config import Settings
from rag.generation.llm import LLMResult
from rag.generation.prompts import GeneratedAnswer
from rag.pipeline import RAGPipeline
from rag.retrieval.rerankers import NoopReranker
from conftest import make_candidates


class FakeLLM:
    model = "fake"

    def __init__(self):
        self.calls = 0

    def generate_structured(self, system, user, schema):
        self.calls += 1
        return LLMResult(GeneratedAnswer(answer="Respuesta [1]", answerable=True, cited_sources=[1]), 10, 5, "fake")


class ScoringReranker(NoopReranker):
    """Simula un reranker real: su score habilita el guardrail de abstención."""
    name = "fake-reranker"


def make_pipeline(score: float, reranker=None) -> RAGPipeline:
    retriever = SimpleNamespace(retrieve=lambda q, f=None: make_candidates(8, score))
    return RAGPipeline(Settings(min_rerank_score=0.05), retriever, reranker or ScoringReranker(),  # type: ignore[arg-type]
                       FakeLLM(), index_name="test", n_chunks=8)


def test_pipeline_answers_with_citations():
    r = make_pipeline(0.9).ask("¿Qué es el bootstrap?")
    assert r.answerable and r.citations[0]["chunk_id"] == "c0"
    assert set(r.timings_ms) == {"retrieve", "rerank", "generate"}


def test_guardrail_skips_llm_when_reranker_finds_nothing_relevant():
    pipe = make_pipeline(0.001)
    r = pipe.ask("¿Cuál es la receta de la paella?")
    assert not r.answerable and pipe.llm.calls == 0 and "No encontré" in r.answer


def test_without_reranker_the_llm_decides_answerability():
    pipe = make_pipeline(0.001, reranker=NoopReranker())   # scores RRF: no son relevancia
    pipe.ask("¿Cuál es la receta de la paella?")
    assert pipe.llm.calls == 1


@pytest.fixture
def client():
    app.state.pipeline, app.state.startup_error = make_pipeline(0.9), None   # sin lifespan
    yield TestClient(app)


def test_api_ask_and_search(client):
    r = client.post("/ask", json={"question": "¿Qué es el bootstrap?", "include_contexts": True})
    assert r.status_code == 200
    body = r.json()
    assert body["answerable"] and body["citations"][0]["section"] == "Ch › s0"
    assert len(body["contexts"]) == 6
    r = client.post("/search", json={"question": "bootstrap", "top_k": 3})
    assert r.status_code == 200 and len(r.json()["results"]) == 3
    assert client.get("/ready").json()["chunks"] == 8


def test_api_validation_and_not_ready(client):
    assert client.post("/ask", json={"question": ""}).status_code == 422
    app.state.pipeline, app.state.startup_error = None, "Falta OPENAI_API_KEY"
    r = client.get("/ready")
    assert r.status_code == 503 and "OPENAI_API_KEY" in r.json()["detail"]
    assert client.post("/search", json={"question": "bootstrap"}).status_code == 503
