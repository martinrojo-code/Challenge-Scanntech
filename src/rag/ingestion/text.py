"""Normalización de texto extraído del PDF y marcadores de página."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter

_HAT_RE = re.compile(r"ˆ\s?(\w)")
_BAR_RE = re.compile(r"¯\s?(\w)")
_TILDE_RE = re.compile(r"˜\s?(\w)")
_WS_RE = re.compile(r"[ \t]+")


def normalize_text(s: str) -> str:
    """NFKC (ligaduras), acentos matemáticos como diacríticos combinados, espacios."""
    # Los acentos matemáticos se reubican ANTES de NFKC: NFKC convierte "¯" en
    # espacio + macron combinante y se perdería la letra a la que pertenece.
    s = _HAT_RE.sub(lambda m: m.group(1) + "\u0302", s)
    s = _BAR_RE.sub(lambda m: m.group(1) + "\u0304", s)
    s = _TILDE_RE.sub(lambda m: m.group(1) + "\u0303", s)
    s = unicodedata.normalize("NFKC", s)
    s = s.replace("­", "")  # soft hyphen
    return _WS_RE.sub(" ", s).strip()


_WORD_RE = re.compile(r"[A-Za-z]+(?:-[A-Za-z]+)*")


def build_vocabulary(lines: list[str]) -> Counter:
    """Vocabulario de palabras que aparecen *dentro* de las líneas (no cortadas)."""
    vocab: Counter = Counter()
    for line in lines:
        # ignoramos la última palabra si la línea termina en guion (está cortada)
        body = line[:-1] if line.endswith("-") else line
        for w in _WORD_RE.findall(body):
            vocab[w.lower()] += 1
    return vocab


def join_lines(lines: list[str], vocab: Counter) -> str:
    """Une líneas de un párrafo resolviendo los guiones de fin de línea.

    ``asso-`` + ``ciated`` → ``associated``; pero ``bias-`` + ``variance`` →
    ``bias-variance`` si esa forma con guion aparece en el resto del libro.
    """
    out = ""
    for line in lines:
        if not out:
            out = line
            continue
        m = re.search(r"([A-Za-z]+)-$", out)
        n = re.match(r"([a-z][A-Za-z]*)", line)
        if m and n:
            left, right = m.group(1), n.group(1)
            joined, hyph = (left + right).lower(), f"{left}-{right}".lower()
            if vocab.get(hyph, 0) > vocab.get(joined, 0):
                out = out + line           # conserva el guion real
            else:
                out = out[:-1] + line      # guion de corte
        else:
            out = f"{out} {line}"
    return out


# Marcador "a partir de acá, página impresa N". Lo consume el chunker para citar
# la página exacta de cada chunk, y luego lo elimina del texto.
PAGE_MARK_RE = re.compile(r"\s*⟦p(-?\d+)⟧")


def page_mark(printed_page: int) -> str:
    return f"⟦p{printed_page}⟧"
