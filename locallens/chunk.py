"""Split extracted documents into overlapping passages with source metadata.

Blocks (paragraphs) are packed into passages of about ``size`` words. A block longer
than ``size`` is split with a sliding window. Consecutive passages share ``overlap``
words so an answer spanning a boundary is still retrievable. Section changes start a
new passage, so a passage is never split across two HTML sections.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

from . import config
from .textutil import read_jsonl, write_jsonl


def _windows(words: list[str], size: int, overlap: int) -> Iterable[list[str]]:
    """Yield overlapping windows over a sequence.

    Args:
        words: The sequence to window (any list).
        size: Maximum window length.
        overlap: Number of items shared by consecutive windows.

    Yields:
        Slices of ``words``; the last window always reaches the end.
    """
    step = max(1, size - overlap)
    for start in range(0, len(words), step):
        yield words[start:start + size]
        if start + size >= len(words):
            break


def chunk_document(doc: dict, size: int = config.PASSAGE_WORDS,
                   overlap: int = config.PASSAGE_OVERLAP) -> list[dict]:
    # group consecutive blocks that share a section into runs of (word, page)
    """Split one extracted document into passages.

    Args:
        doc: A document dict from ``documents.jsonl`` with keys ``doc_id``,
            ``title``, ``url``, ``blocks`` and optionally ``town`` and ``category``.
        size: Target passage length in words.
        overlap: Words shared between consecutive passages within a section.

    Returns:
        A list of passage dicts with keys ``passage_id`` (``<doc_id>-NNNN``),
        ``doc_id``, ``title``, ``url``, ``town``, ``category``, ``section``,
        ``page_start``, ``page_end`` (None for HTML), and ``text``.
    """
    runs: list[tuple[str, list[tuple[str, int | None]]]] = []
    for b in doc["blocks"]:
        tagged = [(w, b["page"]) for w in b["text"].split()]
        if runs and runs[-1][0] == b["section"]:
            runs[-1][1].extend(tagged)
        else:
            runs.append((b["section"], tagged))

    passages = []
    for section, tagged in runs:
        for win in _windows(tagged, size, overlap):
            pages = [p for _, p in win if p is not None]
            passages.append({
                "passage_id": f"{doc['doc_id']}-{len(passages):04d}",
                "doc_id": doc["doc_id"],
                "title": doc["title"],
                "url": doc["url"],
                "town": doc.get("town", ""),
                "category": doc.get("category", ""),
                "section": section,
                "page_start": min(pages) if pages else None,
                "page_end": max(pages) if pages else None,
                "text": " ".join(w for w, _ in win),
            })
    return passages


def source_link(p: dict) -> str:
    """Build the link shown for a search result.

    Args:
        p: A passage dict.

    Returns:
        The source URL, with ``#page=N`` appended for PDF passages so the
        browser opens the right page.
    """
    if p.get("page_start"):
        return f"{p['url']}#page={p['page_start']}"
    return p["url"]


def chunk_all(docs_path: Path = config.DOCUMENTS_FILE, out: Path = config.PASSAGES_FILE,
              size: int = config.PASSAGE_WORDS, overlap: int = config.PASSAGE_OVERLAP,
              log=print) -> int:
    """Chunk every document in ``documents.jsonl`` into ``passages.jsonl``.

    Args:
        docs_path: Input ``documents.jsonl``.
        out: Output ``passages.jsonl`` (overwritten).
        size: Target passage length in words.
        overlap: Words shared between consecutive passages.
        log: Function called with progress messages.

    Returns:
        The number of passages written.
    """
    passages = [p for d in read_jsonl(docs_path) for p in chunk_document(d, size, overlap)]
    n = write_jsonl(out, passages)
    log(f"wrote {n} passages -> {out}")
    return n
