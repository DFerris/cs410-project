from locallens.chunk import chunk_document, source_link


def doc(blocks):
    return {"doc_id": "d1", "title": "T", "url": "https://x.gov/a.pdf", "blocks": blocks}


def words(n, prefix="w"):
    return " ".join(f"{prefix}{i}" for i in range(n))


def test_short_blocks_in_same_section_are_packed_together():
    ps = chunk_document(doc([
        {"text": "alpha beta", "section": "S", "page": None},
        {"text": "gamma", "section": "S", "page": None},
    ]), size=10, overlap=2)
    assert [p["text"] for p in ps] == ["alpha beta gamma"]


def test_long_text_uses_overlapping_windows():
    ps = chunk_document(doc([{"text": words(25), "section": "", "page": None}]), size=10, overlap=3)
    texts = [p["text"].split() for p in ps]
    assert all(len(t) <= 10 for t in texts)
    assert texts[0][-3:] == texts[1][:3]          # overlap
    assert texts[-1][-1] == "w24"                  # nothing dropped


def test_new_section_starts_new_passage():
    ps = chunk_document(doc([
        {"text": "one", "section": "A", "page": None},
        {"text": "two", "section": "B", "page": None},
    ]), size=10, overlap=2)
    assert [(p["section"], p["text"]) for p in ps] == [("A", "one"), ("B", "two")]


def test_page_range_and_pdf_link():
    ps = chunk_document(doc([
        {"text": words(4), "section": "", "page": 3},
        {"text": words(4, "v"), "section": "", "page": 4},
    ]), size=10, overlap=2)
    assert (ps[0]["page_start"], ps[0]["page_end"]) == (3, 4)
    assert source_link(ps[0]) == "https://x.gov/a.pdf#page=3"
