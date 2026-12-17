"""Extracción y limpieza del PDF consciente del layout.

El PDF (ISLP, maquetado en LaTeX/InDesign) tiene una tipografía muy regular que
aprovechamos para clasificar cada *span* de texto:

* Cuerpo ................ LMRoman10 (x ≈ 91–414)
* Código de los labs .... LMMono8 / LMMonoLt10-Bold (``In [n]:`` / ``Out[n]:``)
* Notas al margen ....... x ≥ 416 (términos clave): se guardan como ``key_terms``
* Encabezado de página .. y < 45 (número de página + capítulo/sección): se descarta
* Texto de figuras ...... fuentes de los gráficos (Arial, Helvetica, Calibri…): se descarta
* Fórmulas .............. fuentes CM*; los grandes operadores (CMEX) se re-mapean a ∑/∏

La estructura (capítulo › sección › subsección) sale del TOC embebido en el PDF.
Salida: ``sections.jsonl`` con un registro por nodo del TOC.
"""

from __future__ import annotations

import json
import logging
import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

import pymupdf

from rag.ingestion.text import build_vocabulary, join_lines, normalize_text, page_mark

log = logging.getLogger(__name__)

# --- Constantes de layout (medidas sobre el PDF, ver README) -----------------
PRINTED_PAGE_OFFSET = 9          # página impresa = página PDF − 9
HEADER_MAX_Y = 45.0              # encabezados corridos
FOOTER_MIN_Y = 655.0             # pie de Springer en páginas de apertura
MARGIN_MIN_X = 416.0             # columna de notas al margen
BODY_X = 91.0                    # margen izquierdo del cuerpo
PARA_INDENT_X = 99.0             # sangría de primera línea de párrafo
SAME_ROW_TOL = 2.5               # spans con |Δy| menor van en la misma fila
PARA_GAP = 17.0                  # salto vertical que indica nuevo párrafo

KEEP_FONT_PREFIXES = ("LM", "CM", "AdobePi")
CMEX_MAP = {")": "∑", "E": "∏"}  # glifos de operadores grandes en CMEX10

# Páginas PDF (1-based) que no son contenido: portada, dedicatoria, índice de
# contenidos e índice analítico.
SKIP_TOC_TITLES = {"Contents", "Index"}
FIRST_CONTENT_PAGE = 3


@dataclass
class Row:
    """Una fila visual: spans de la misma página y misma línea base."""

    page: int          # 1-based (PDF)
    y: float
    x0: float
    text: str
    kind: str          # "text" | "code"
    size: float


@dataclass
class Section:
    section_id: str
    title: str
    level: int
    breadcrumb: list[str]
    chapter: int | None
    content_type: str              # theory | lab | exercise | front
    pdf_page_start: int
    pdf_page_end: int
    text_md: str = ""
    key_terms: list[str] = field(default_factory=list)

    @property
    def printed_pages(self) -> tuple[int, int]:
        return (self.pdf_page_start - PRINTED_PAGE_OFFSET, self.pdf_page_end - PRINTED_PAGE_OFFSET)



# =============================================================================
# Extracción de filas por página
# =============================================================================


def _is_code_span(span: dict) -> bool:
    font = span["font"]
    return font.startswith("LMMonoLt") or (font.startswith("LMMono") and span["size"] < 8.5)


def extract_page_rows(page: pymupdf.Page, page_no: int) -> tuple[list[Row], list[tuple[float, str]], dict]:
    """Devuelve (filas de contenido, notas al margen [(y, texto)], estadísticas)."""
    stats: Counter = Counter()
    # Cada línea de PyMuPDF → un "fragmento" con sus spans en orden de stream (ese
    # orden conserva p.ej. ``ˆβ0``); los spans se unen sin espacio si están pegados.
    pieces: list[tuple[float, float, float, str, str, float]] = []  # y, x0, x1, text, kind, size
    margin: list[tuple[float, str]] = []

    for block in page.get_text("dict", sort=False)["blocks"]:
        for line in block.get("lines", []):
            text, x_first, x_last = "", None, None
            sizes: Counter = Counter()
            kinds: Counter = Counter()
            for span in line["spans"]:
                t = span["text"]
                if not t.strip():
                    if text:
                        text += " "
                    continue
                x0, y0, x1, _ = span["bbox"]
                font = span["font"]
                if y0 < HEADER_MAX_Y:
                    stats["header"] += 1
                    continue
                if y0 > FOOTER_MIN_Y and font.startswith("TimesNewRoman"):
                    stats["footer"] += 1
                    continue
                if not font.startswith(KEEP_FONT_PREFIXES):
                    stats["figure_text"] += 1
                    continue
                if x0 >= MARGIN_MIN_X:
                    margin.append((y0, t.strip()))
                    stats["margin"] += 1
                    continue
                if font.startswith("CMEX"):
                    t = "".join(CMEX_MAP.get(c, c) for c in t)
                if text and x_last is not None and x0 - x_last > 1.2 and not text.endswith(" ") and not t.startswith(" "):
                    text += " "
                text += t
                x_first = x0 if x_first is None else min(x_first, x0)
                x_last = x1
                n = len(t.strip())
                sizes[round(span["size"], 1)] += n
                kinds["code" if _is_code_span(span) else "text"] += n
                stats["kept"] += 1
            if text.strip():
                pieces.append((line["bbox"][1], x_first, x_last, text, kinds.most_common(1)[0][0],
                               sizes.most_common(1)[0][0]))

    # Agrupar en filas por línea base (y) y tipo; esto reconstruye además las
    # filas de tablas y de los ``Out[n]`` que PyMuPDF entrega celda por celda.
    pieces.sort(key=lambda p: (round(p[0], 1), p[1]))
    rows: list[Row] = []
    for y, x0, _x1, text, kind, size in pieces:
        last = rows[-1] if rows else None
        if last and last.kind == kind and abs(last.y - y) < SAME_ROW_TOL:
            last.text = last.text.rstrip() + " " + text.lstrip()
        else:
            rows.append(Row(page_no, y, x0, text, kind, size))
    for r in rows:
        r.text = r.text.rstrip() if r.kind == "code" else normalize_text(r.text)
    return rows, margin, dict(stats)


def merge_margin_notes(notes: list[tuple[float, str]]) -> list[str]:
    """Las notas al margen ocupan 1–3 líneas consecutivas: se unen en un término."""
    terms: list[str] = []
    prev_y = None
    for y, t in sorted(notes):
        if prev_y is not None and y - prev_y < 12.5 and terms:
            prev = terms[-1]
            # nombres de funciones partidos (``.fit_`` + ``transform()``) van sin espacio
            terms[-1] = prev + t if prev.endswith(("_", ".", "(")) else join_lines([prev, t], Counter())
        else:
            terms.append(t)
        prev_y = y
    return [normalize_text(t) for t in terms if len(t) > 1]


# =============================================================================
# Estructura (TOC) y armado de secciones
# =============================================================================

_NUM_PREFIX = re.compile(r"^\d+(\.\d+)*\s+")


def _norm_title(s: str) -> str:
    s = normalize_text(s).lower()
    s = _NUM_PREFIX.sub("", s)
    return re.sub(r"[^a-z0-9]+", "", s)


def _content_type(breadcrumb: list[str]) -> str:
    joined = " ".join(breadcrumb)
    if "Lab:" in joined:
        return "lab"
    if "Exercises" in joined:
        return "exercise"
    if breadcrumb and breadcrumb[0] in {"Preface"}:
        return "front"
    return "theory"


def _section_id(title: str, breadcrumb: list[str], used: set[str]) -> str:
    m = re.match(r"^(\d+(?:\.\d+)*)\s", title)
    if m:
        base = m.group(1)
    else:
        parent = next((re.match(r"^(\d+(?:\.\d+)*)\s", b) for b in reversed(breadcrumb[:-1])), None)
        prefix = parent.group(1) + "-" if parent else ""
        base = prefix + re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
    sid, i = base, 2
    while sid in used:
        sid, i = f"{base}-{i}", i + 1
    used.add(sid)
    return sid


def _find_heading_row(rows: list[Row], page: int, title: str) -> int | None:
    """Índice de la fila que contiene el título en su página (o None)."""
    target = _norm_title(title)
    candidates = [i for i, r in enumerate(rows) if r.page == page and r.kind == "text"]
    for i in candidates:
        if _norm_title(rows[i].text) == target:
            return i
    # títulos que ocupan dos filas (número y texto en líneas distintas) o con ruido
    for i in candidates:
        t = _norm_title(rows[i].text)
        if t and len(t) >= 4 and (target.startswith(t) or t.startswith(target)):
            return i
    return None


def _rows_to_markdown(rows: list[Row], vocab: Counter) -> str:
    """Convierte filas en Markdown: párrafos, bloques de código y captions."""
    blocks: list[str] = []
    para: list[str] = []
    code: list[str] = []
    prev: Row | None = None
    pending_page: list[int] = []  # marcador de página a emitir al cerrar el bloque actual

    def page_marker() -> str:
        return page_mark(pending_page.pop()) if pending_page else ""

    def flush_para() -> None:
        if para:
            txt = join_lines(para, vocab)
            txt = re.sub(r"^(FIGURE|TABLE)\s+(\d+\.\d+)\.", r"**\1 \2.**", txt)
            txt = re.sub(r"^Algorithm\s+(\d+\.\d+)", r"**Algorithm \1**", txt)
            mark = page_marker()
            blocks.append(f"{txt} {mark}" if mark else txt)
            para.clear()

    def flush_code() -> None:
        if code:
            blocks.append("```python\n" + "\n".join(code).rstrip() + "\n```")
            code.clear()
            mark = page_marker()
            if mark:
                blocks.append(mark)

    for r in rows:
        if prev is not None and r.page != prev.page:
            pending_page[:] = [r.page - PRINTED_PAGE_OFFSET]
        if r.kind == "code":
            flush_para()
            m = re.match(r"^\s*((?:In|Out)\s*\[\d+\]:)\s*(.*)$", r.text)
            if m:
                code.append(f"{m.group(1)} {m.group(2)}".rstrip())
            else:
                char_w = max(r.size, 7.0) * 0.525
                indent = max(0, round((r.x0 - BODY_X) / char_w))
                code.append(" " * min(indent, 40) + r.text.strip())
        else:
            flush_code()
            new_para = (
                prev is None
                or prev.kind != "text"
                or r.page != prev.page and r.x0 > PARA_INDENT_X
                or r.page == prev.page and (r.y - prev.y) > PARA_GAP
                or r.x0 > PARA_INDENT_X and r.x0 < PARA_INDENT_X + 6
                or abs(r.size - prev.size) > 0.6
                or re.match(r"^(FIGURE|TABLE)\s+\d+\.\d+\.", r.text) is not None
            )
            if new_para:
                flush_para()
            para.append(r.text)
        prev = r
    flush_para()
    flush_code()
    return "\n\n".join(b for b in blocks if b.strip())


def extract_sections(pdf_path: Path) -> tuple[list[Section], dict]:
    doc = pymupdf.open(pdf_path)
    toc = doc.get_toc()

    # 1) filas de todo el documento + notas al margen por página
    rows: list[Row] = []
    margin_by_page: dict[int, list[tuple[float, str]]] = {}
    stats: Counter = Counter()
    for pno in range(FIRST_CONTENT_PAGE, doc.page_count + 1):
        page_rows, notes, st = extract_page_rows(doc[pno - 1], pno)
        rows.extend(page_rows)
        margin_by_page[pno] = notes
        stats.update(st)

    vocab = build_vocabulary([r.text for r in rows if r.kind == "text"])

    # 2) ubicar cada entrada del TOC en el flujo de filas
    used: set[str] = set()
    stack: list[str] = []
    # (fila donde empieza el contenido, fila del título o None si no se encontró, sección)
    starts: list[tuple[int, int | None, Section | None]] = []
    for idx, (level, title, page) in enumerate(toc):
        title = normalize_text(title)
        stack = stack[: level - 1] + [title]
        skip = title in SKIP_TOC_TITLES
        end_page = toc[idx + 1][2] if idx + 1 < len(toc) else doc.page_count
        title_idx = _find_heading_row(rows, page, title)
        if title_idx is None:
            content_idx = next((i for i, r in enumerate(rows) if r.page >= page), len(rows))
            stats["heading_fallback"] += 1
        else:
            content_idx = title_idx + 1
        chapter_m = re.match(r"^(\d+)\s", stack[0])
        sec = None if skip else Section(
            section_id=_section_id(title, list(stack), used),
            title=title,
            level=level,
            breadcrumb=list(stack),
            chapter=int(chapter_m.group(1)) if chapter_m else None,
            content_type=_content_type(stack),
            pdf_page_start=page,
            pdf_page_end=max(page, end_page),
        )
        starts.append((content_idx, title_idx, sec))

    # 3) contenido de cada sección = filas entre su inicio y el título de la siguiente
    sections: list[Section] = []
    for i, (start, _, sec) in enumerate(starts):
        if sec is None:
            continue
        if i + 1 < len(starts):
            nxt_content, nxt_title, _ = starts[i + 1]
            end = nxt_title if nxt_title is not None else nxt_content
        else:
            end = len(rows)
        sec_rows = rows[start:end]
        # títulos partidos en dos filas: descartamos una fila inicial que sea solo el número
        while sec_rows and re.fullmatch(r"\d+(\.\d+)*", sec_rows[0].text.strip()):
            sec_rows = sec_rows[1:]
        sec.text_md = _rows_to_markdown(sec_rows, vocab)
        if sec_rows:
            sec.pdf_page_start = sec_rows[0].page
            sec.pdf_page_end = sec_rows[-1].page
            y_min, y_max = sec_rows[0].y, sec_rows[-1].y
            terms: list[str] = []
            for p in range(sec.pdf_page_start, sec.pdf_page_end + 1):
                notes = [
                    (y, t) for y, t in margin_by_page.get(p, [])
                    if not (p == sec.pdf_page_start and y < y_min - 5)
                    and not (p == sec.pdf_page_end and y > y_max + 5)
                ]
                terms.extend(merge_margin_notes(notes))
            sec.key_terms = list(dict.fromkeys(terms))
        sections.append(sec)

    stats["sections"] = len(sections)
    stats["empty_sections"] = sum(1 for s in sections if len(s.text_md) < 20)
    return sections, dict(stats)


# =============================================================================
# Diagnóstico de calidad (antes/después)
# =============================================================================


def quality_report(pdf_path: Path, sections: list[Section]) -> dict:
    """Cuenta "basura" típica en la extracción plana vs. la limpia."""
    doc = pymupdf.open(pdf_path)
    raw = "\n".join(doc[p].get_text() for p in range(FIRST_CONTENT_PAGE - 1, doc.page_count))
    clean = "\n".join(s.text_md for s in sections)

    def count(txt: str) -> dict:
        lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
        return {
            "chars": len(txt),
            "numeric_only_lines": sum(bool(re.fullmatch(r"[-−]?\d+(\.\d+)?", ln)) for ln in lines),
            "line_end_hyphens": len(re.findall(r"[a-z]-\n[a-z]", txt)),
            "running_headers": len(re.findall(r"^\d+\n\d+\. [A-Z]", txt, flags=re.M)),
        }

    return {"raw": count(raw), "clean": count(clean)}


def run(pdf_path: Path, out_path: Path) -> list[Section]:
    sections, stats = extract_sections(pdf_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for s in sections:
            rec = asdict(s)
            rec["printed_page_start"], rec["printed_page_end"] = s.printed_pages
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    report = {"stats": stats, "quality": quality_report(pdf_path, sections)}
    (out_path.parent / "ingest_report.json").write_text(json.dumps(report, indent=2))
    log.info("ingest: %d secciones → %s | %s", len(sections), out_path, stats)
    return sections


def load_sections(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]
