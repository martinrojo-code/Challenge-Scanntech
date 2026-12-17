from rag.ingestion.chunking import chunk_fixed, chunk_structural, count_tokens

PARA = "Lorem ipsum dolor sit amet, consectetur adipiscing elit. " * 12  # ~170 tokens


def section(text: str, sid: str = "3.6.2") -> dict:
    return {"section_id": sid, "breadcrumb": ["3 Linear Regression", f"{sid} Lab"], "chapter": 3,
            "content_type": "lab", "printed_page_start": 117, "printed_page_end": 119,
            "key_terms": ["sm.OLS()"], "text_md": text}


def test_code_block_stays_with_its_introduction_and_fences_are_balanced():
    code = "```python\nIn [10]: y = Boston['medv']\nmodel = sm.OLS(y, X)\n```"
    text = "\n\n".join([PARA, PARA, "We extract the response, and fit the model.", code, PARA, PARA])
    chunks = chunk_structural([section(text)], target_tokens=300, max_tokens=500)
    assert len(chunks) > 1
    assert all(c.text.count("```") % 2 == 0 for c in chunks)
    holder = next(c for c in chunks if "sm.OLS(y, X)" in c.text)
    assert "We extract the response" in holder.text


def test_page_markers_give_per_chunk_pages_and_are_removed():
    text = "\n\n".join([PARA, PARA + " ⟦p118⟧", PARA, PARA + " ⟦p119⟧", PARA, PARA])
    chunks = chunk_structural([section(text)], target_tokens=300, max_tokens=500)
    assert all("⟦" not in c.text for c in chunks)
    assert chunks[0].page_start == 117
    assert chunks[-1].page_end == 119
    assert all(c.page_start <= c.page_end for c in chunks)


def test_structural_chunks_respect_max_size_and_have_unique_ids():
    chunks = chunk_structural([section("\n\n".join([PARA] * 20))], target_tokens=300, max_tokens=500)
    assert all(count_tokens(c.text) <= 500 + 60 for c in chunks)
    assert len({c.chunk_id for c in chunks}) == len(chunks)


def test_fixed_chunks_track_all_covered_sections():
    secs = [section(PARA * 3, "1.1"), section(PARA * 3, "1.2")]
    chunks = chunk_fixed(secs, size_tokens=400, overlap_tokens=50)
    assert any(set(c.section_ids) == {"1.1", "1.2"} for c in chunks)
