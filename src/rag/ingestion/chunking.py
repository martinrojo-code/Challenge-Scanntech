"""Chunking estructural (por sección del TOC) y chunking fijo (baseline).

Estructural:
* Unidad base = sección del TOC; si excede ``max_tokens`` se parte por bloques.
* Bloques atómicos: párrafo, bloque de código, caption. Un bloque de código se
  mantiene pegado al párrafo que lo introduce ("We extract the response…" + código).
* Solapamiento: las últimas oraciones del chunk anterior (~``overlap`` tokens).
* Cada chunk lleva un *contextual header* con la ruta capítulo › sección › subsección.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict
from pathlib import Path

from rag.domain import Chunk
from rag.ingestion.text import PAGE_MARK_RE

_SENT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z(])")
_FORMULA_RE = re.compile(r"[∑∏β̂θλσ≈≤≥∥−]|\(\d+\.\d+\)")


def count_tokens(text: str) -> int:
    """Estimación barata (≈4 caracteres/token en inglés). Suficiente para dimensionar chunks."""
    return max(1, len(text) // 4)


def _blocks(text_md: str) -> list[str]:
    """Separa en bloques y pega cada bloque de código al párrafo anterior."""
    raw = [b for b in text_md.split("\n\n") if b.strip()]
    # reunir bloques de código que se partieron por líneas vacías internas
    merged: list[str] = []
    in_code = False
    for b in raw:
        if in_code:
            merged[-1] += "\n\n" + b
        else:
            merged.append(b)
        if b.count("```") % 2 == 1:
            in_code = not in_code
    out: list[str] = []
    for b in merged:
        if b.startswith("```") and out and not out[-1].startswith("```"):
            out[-1] = out[-1] + "\n\n" + b
        else:
            out.append(b)
    return out


def _split_oversized(block: str, max_tokens: int) -> list[str]:
    """Parte un bloque enorme por oraciones (prosa) o por líneas (código)."""
    if count_tokens(block) <= max_tokens:
        return [block]
    is_code = "```" in block
    units = block.split("\n") if is_code else _SENT_RE.split(block)
    parts, cur = [], ""
    for u in units:
        cand = f"{cur}\n{u}" if (cur and is_code) else (f"{cur} {u}" if cur else u)
        if count_tokens(cand) > max_tokens and cur:
            parts.append(cur)
            cur = u
        else:
            cur = cand
    if cur:
        parts.append(cur)
    if is_code:  # cerrar/abrir fences en cada parte
        fixed = []
        for p in parts:
            if p.count("```") % 2 == 1:
                p = p + "\n```" if p.lstrip().startswith("```") or "```python" in p else "```python\n" + p
            fixed.append(p)
        parts = fixed
    return parts


def _tail_overlap(text: str, overlap_tokens: int) -> str:
    """Últimas oraciones de prosa (no código) hasta ~overlap_tokens."""
    if overlap_tokens <= 0 or text.rstrip().endswith("```"):
        return ""
    sents = _SENT_RE.split(text.split("\n\n")[-1])
    tail: list[str] = []
    for s in reversed(sents):
        if count_tokens(" ".join([s, *tail])) > overlap_tokens:
            break
        tail.insert(0, s)
    return " ".join(tail)


def strip_page_marks(text: str, start_page: int) -> tuple[str, int, int]:
    """Quita los marcadores ⟦pN⟧ y devuelve (texto, página inicial, página final)."""
    pages = [int(p) for p in PAGE_MARK_RE.findall(text)]
    clean = PAGE_MARK_RE.sub("", text).strip()
    # un marcador al final del texto indica que lo que sigue está en otra página
    if pages and text.rstrip().endswith("⟧"):
        pages = pages[:-1]
    return clean, start_page, max([start_page, *pages])


def _last_page(text: str, current: int) -> int:
    pages = PAGE_MARK_RE.findall(text)
    return int(pages[-1]) if pages else current


def _make_chunk(sec: dict, idx: int, text: str, start_page: int) -> Chunk:
    clean, p0, p1 = strip_page_marks(text, start_page)
    return Chunk(
        chunk_id=f"{sec['section_id']}__{idx:02d}",
        section_ids=[sec["section_id"]],
        breadcrumb=" › ".join(sec["breadcrumb"]),
        chapter=sec["chapter"],
        content_type=sec["content_type"],
        page_start=p0,
        page_end=p1,
        key_terms=sec["key_terms"],
        text=clean,
        has_code="```" in clean,
        has_formula=bool(_FORMULA_RE.search(clean)),
    )


def chunk_structural(sections: list[dict], target_tokens: int = 450, max_tokens: int = 800,
                     overlap_tokens: int = 60, min_tokens: int = 15) -> list[Chunk]:
    chunks: list[Chunk] = []
    for sec in sections:
        text = sec["text_md"].strip()
        page = sec["printed_page_start"]
        if count_tokens(PAGE_MARK_RE.sub("", text)) < min_tokens:
            continue
        if count_tokens(text) <= max_tokens:
            chunks.append(_make_chunk(sec, 0, text, page))
            continue
        blocks = [p for b in _blocks(text) for p in _split_oversized(b, max_tokens)]
        cur: list[str] = []
        cur_page = page            # página en la que empieza el chunk en construcción
        idx = 0
        bodies: list[tuple[str, int]] = []
        for b in blocks:
            cur_tokens = count_tokens("\n\n".join(cur))
            if cur and cur_tokens + count_tokens(b) > target_tokens:
                body = "\n\n".join(cur)
                bodies.append((body, cur_page))
                idx += 1
                page = _last_page(body, page)
                overlap = _tail_overlap(PAGE_MARK_RE.sub("", body), overlap_tokens)
                cur = [overlap] if overlap else []
                cur_page = page
            cur.append(b)
        if cur:
            body = "\n\n".join(cur)
            # un resto muy chico se funde con el chunk anterior de la misma sección
            if bodies and count_tokens(body) < target_tokens // 4:
                prev_body, prev_page = bodies[-1]
                bodies[-1] = (prev_body + "\n\n" + body, prev_page)
            else:
                bodies.append((body, cur_page))
        chunks.extend(_make_chunk(sec, i, b, p) for i, (b, p) in enumerate(bodies))
    return chunks


def chunk_fixed(sections: list[dict], size_tokens: int = 500, overlap_tokens: int = 60) -> list[Chunk]:
    """Baseline: ventanas de tamaño fijo sobre el texto continuo, ignorando la estructura."""
    # texto continuo con el rango de caracteres de cada sección
    spans: list[tuple[int, int, dict]] = []
    full = ""
    for sec in sections:
        if not sec["text_md"].strip():
            continue
        start = len(full)
        full += sec["text_md"] + "\n\n"
        spans.append((start, len(full), sec))
    size_c, step_c = size_tokens * 4, (size_tokens - overlap_tokens) * 4
    chunks: list[Chunk] = []
    for i, start in enumerate(range(0, len(full), step_c)):
        end = min(start + size_c, len(full))
        covered = [s for a, b, s in spans if a < end and b > start]
        first = covered[0]
        first_start = next(a for a, _, s in spans if s is first)
        start_page = _last_page(full[first_start:start], first["printed_page_start"])
        text, p0, p1 = strip_page_marks(full[start:end], start_page)
        chunks.append(Chunk(
            chunk_id=f"fixed__{i:04d}",
            section_ids=[s["section_id"] for s in covered],
            breadcrumb=" › ".join(first["breadcrumb"]),
            chapter=first["chapter"],
            content_type=first["content_type"],
            page_start=p0,
            page_end=p1,
            key_terms=[],
            text=text,
            has_code="```" in text,
            has_formula=bool(_FORMULA_RE.search(text)),
        ))
        if end == len(full):
            break
    return chunks


def save_chunks(chunks: list[Chunk], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")


def load_chunks(path: Path) -> list[Chunk]:
    with path.open(encoding="utf-8") as f:
        return [Chunk(**json.loads(line)) for line in f]
