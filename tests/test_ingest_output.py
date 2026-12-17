"""Chequeos sobre la salida real de la ingesta (se saltean si no se corrió `rag ingest`)."""

import re
from pathlib import Path

import pytest

from rag.ingestion.pdf_parser import load_sections

SECTIONS = Path("data/processed/sections.jsonl")
pytestmark = pytest.mark.skipif(not SECTIONS.exists(), reason="correr `rag ingest` primero")


@pytest.fixture(scope="module")
def sections():
    return {s["section_id"]: s for s in load_sections(SECTIONS)}


def test_structure_comes_from_toc(sections):
    assert len(sections) > 300
    assert sections["6.2.2"]["breadcrumb"][-1] == "6.2.2 The Lasso"
    assert sections["3.6.2"]["content_type"] == "lab"
    assert sections["6.6-applied"]["content_type"] == "exercise"


def test_no_running_headers_or_broken_hyphens(sections):
    text = "\n".join(s["text_md"] for s in sections.values())
    # encabezado corrido típico: "72" + "3. Linear Regression" en líneas propias
    assert not re.search(r"^\d+\. (Linear Regression|Classification|Resampling Methods)$", text, flags=re.M)
    assert "asso- ciated" not in text and "associated" in text


def test_code_and_margin_notes_are_preserved(sections):
    lab = sections["3.6.2"]
    assert "```python" in lab["text_md"] and "model = sm.OLS(y, X)" in lab["text_md"]
    assert "sm.OLS()" in lab["key_terms"]
    assert "likelihood function" in sections["4.3.2"]["key_terms"]


def test_math_is_readable(sections):
    assert "β̂0 = 7.03 and β̂1 = 0.0475" in sections["3.1.1"]["text_md"]
