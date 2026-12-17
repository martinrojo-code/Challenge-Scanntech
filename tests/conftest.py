from rag.domain import Candidate, Chunk


def make_chunk(cid: str, section: str = "1.1", text: str = "text", page: int = 10) -> Chunk:
    return Chunk(chunk_id=cid, section_ids=[section], breadcrumb=f"Ch › {section}", chapter=1,
                 content_type="theory", page_start=page, page_end=page, key_terms=[], text=text,
                 has_code=False, has_formula=False)


def make_candidates(n: int, score: float = 0.9) -> list[Candidate]:
    return [Candidate(make_chunk(f"c{i}", section=f"s{i}"), score) for i in range(n)]
