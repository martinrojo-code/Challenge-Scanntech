from collections import Counter

from rag.ingestion.pdf_parser import merge_margin_notes
from rag.ingestion.text import join_lines, normalize_text


def test_math_accents_become_combining_marks():
    assert normalize_text("ˆβ0 and ¯x") == "β̂0 and x̄"


def test_ligatures_and_spaces_are_normalized():
    assert normalize_text("ﬁt   the  model") == "fit the model"


def test_line_break_hyphen_is_removed():
    assert join_lines(["is asso-", "ciated with"], Counter()) == "is associated with"


def test_real_hyphen_is_kept_when_book_uses_it():
    vocab = Counter({"bias-variance": 12, "biasvariance": 0})
    assert join_lines(["the bias-", "variance trade-off"], vocab) == "the bias-variance trade-off"


def test_margin_notes_spanning_lines_are_merged():
    notes = [(100.0, "likelihood"), (110.0, "function"), (300.0, ".fit_"), (310.0, "transform()")]
    assert merge_margin_notes(notes) == ["likelihood function", ".fit_transform()"]
