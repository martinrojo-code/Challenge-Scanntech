import pytest

from rag.evaluation.metrics import retrieval_metrics
from rag.generation.prompts import GeneratedAnswer, build_user_prompt, citations_from
from rag.retrieval.hybrid import rrf_fuse
from conftest import make_candidates


def test_rrf_rewards_documents_ranked_well_by_both_retrievers():
    fused = rrf_fuse({"dense": ["a", "b", "c"], "bm25": ["b", "d", "a"]}, k=60)
    order = [d for d, _, _ in fused]
    assert order[0] == "b"                       # 2º y 1º > 1º y 3º
    assert set(order) == {"a", "b", "c", "d"}
    assert fused[0][2] == {"dense": 2, "bm25": 1}


def test_retrieval_metrics_are_section_level():
    cands = make_candidates(4)                   # secciones s0..s3
    m = retrieval_metrics(cands, {"s2"})
    assert m["hit@1"] == 0 and m["hit@3"] == 1 and m["mrr@10"] == pytest.approx(1 / 3)


def test_prompt_numbers_sources_and_citations_ignore_invalid_ids():
    cands = make_candidates(3)
    prompt = build_user_prompt("¿Qué es el lasso?", cands)
    assert '<source id="1"' in prompt and '<source id="3"' in prompt and "<question>" in prompt
    ans = GeneratedAnswer(answer="x [1][7]", answerable=True, cited_sources=[1, 7, 1])
    cites = citations_from(ans, cands)
    assert [c["id"] for c in cites] == [1]
