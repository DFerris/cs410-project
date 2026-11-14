from locallens.textutil import normalize, tokenize


def test_normalize_joins_hyphenated_breaks_and_whitespace():
    assert normalize("green-\nway   project\n\n\n\nphase  2") == "greenway project\n\nphase 2"


def test_tokenize_stems_and_drops_stopwords():
    assert tokenize("The Greenways are being widened") == ["greenway", "widen"]


def test_tokenize_keeps_numbers():
    assert "2025" in tokenize("Construction begins in 2025")
