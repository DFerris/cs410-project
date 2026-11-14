"""Turn raw HTML/PDF files into normalized, structured text.

Each document becomes a list of *blocks* ``{"text", "section", "page"}`` so the
chunker can keep section headings (HTML) and page numbers (PDF) as metadata.
"""

from __future__ import annotations

import logging
from pathlib import Path

from bs4 import BeautifulSoup
from pypdf import PdfReader

from . import config
from .collect import load_meta
from .textutil import normalize, write_jsonl

logging.getLogger("pypdf").setLevel(logging.ERROR)

BOILERPLATE_TAGS = ["script", "style", "noscript", "nav", "header", "footer",
                    "aside", "form", "iframe", "svg", "button"]
BOILERPLATE_HINTS = ("nav", "menu", "breadcrumb", "footer", "header", "sidebar",
                     "cookie", "skip", "social", "share", "alert-bar")
HEADINGS = {"h1", "h2", "h3", "h4"}
TEXT_TAGS = HEADINGS | {"p", "li", "td", "th", "dd", "dt", "blockquote", "pre", "figcaption"}


def _is_boilerplate(tag) -> bool:
    """Guess whether an element is navigation, a banner, or other page chrome.

    Args:
        tag: A BeautifulSoup element.

    Returns:
        True if its id, class, or role contains a hint from ``BOILERPLATE_HINTS``.
    """
    if tag.attrs is None:
        return False
    attrs = " ".join([tag.get("id") or "", *(tag.get("class") or []), tag.get("role") or ""]).lower()
    return any(h in attrs for h in BOILERPLATE_HINTS)


def extract_html(raw: bytes) -> tuple[str, list[dict]]:
    """Extract the title and main-content text blocks from an HTML page.

    Removes scripts, nav, headers, footers, and other page chrome, then walks the
    ``<main>``/``<article>`` element (or ``<body>``). Each paragraph, list item,
    or table cell becomes one block. The nearest preceding h2-h4 heading is
    recorded as the block's section; the h1 is used as the title.

    Args:
        raw: The HTML file's bytes.

    Returns:
        A ``(title, blocks)`` tuple. ``title`` may be empty; each block is a dict
        ``{"text": str, "section": str, "page": None}``.
    """
    soup = BeautifulSoup(raw, "lxml")
    title = ""
    if soup.title and soup.title.string:
        title = normalize(soup.title.string)
    for t in soup(BOILERPLATE_TAGS):
        t.decompose()
    for t in soup.find_all(_is_boilerplate):
        if t.name not in ("html", "body", "main"):
            t.decompose()
    root = soup.find("main") or soup.find(attrs={"role": "main"}) or soup.find("article") or soup.body or soup

    h1 = root.find("h1")
    if h1 and h1.get_text(strip=True):
        title = normalize(h1.get_text(" "))

    blocks, section = [], ""
    for el in root.find_all(TEXT_TAGS):
        # skip containers whose text will be emitted by a nested text tag
        if el.name in ("li", "td", "dd", "blockquote") and el.find(TEXT_TAGS - HEADINGS):
            continue
        text = normalize(el.get_text(" "))
        if not text:
            continue
        if el.name in HEADINGS:
            section = "" if el.name == "h1" else text   # h1 is the title, not a section
            continue
        blocks.append({"text": text, "section": section, "page": None})
    return title, blocks


def extract_pdf(path: Path) -> tuple[str, list[dict]]:
    """Extract the title and paragraph blocks from a PDF.

    Paragraphs are split on blank lines within each page, and hard line wraps
    are joined. Scanned PDFs without a text layer produce no blocks.

    Args:
        path: Path to the PDF file.

    Returns:
        A ``(title, blocks)`` tuple. The title comes from PDF metadata, falling
        back to the first 120 characters of text. Each block is a dict
        ``{"text": str, "section": "", "page": int}`` with 1-based page numbers.
    """
    reader = PdfReader(str(path))
    title = ""
    if reader.metadata and reader.metadata.title:
        title = normalize(str(reader.metadata.title))
    blocks = []
    for i, page in enumerate(reader.pages, start=1):
        try:
            text = normalize(page.extract_text() or "")
        except Exception:  # malformed page; keep going
            continue
        # PDF text has hard line wraps; paragraphs are separated by blank lines
        for para in text.split("\n\n"):
            para = " ".join(para.split("\n")).strip()
            if len(para) > 1:
                blocks.append({"text": para, "section": "", "page": i})
    if not title and blocks:
        title = blocks[0]["text"][:120]
    return title, blocks


def extract_all(raw_dir: Path = config.RAW_DIR, out: Path = config.DOCUMENTS_FILE, log=print) -> int:
    """Extract every document in the raw store into ``documents.jsonl``.

    Documents that fail to parse or yield no text are logged and skipped. A
    title from the manual manifest takes precedence over the extracted one.

    Args:
        raw_dir: Directory containing raw files and ``meta.jsonl``.
        out: Output ``documents.jsonl`` path (overwritten).
        log: Function called with progress messages.

    Returns:
        The number of documents written.
    """
    meta = load_meta(raw_dir / "meta.jsonl")
    docs = []
    for m in meta.values():
        path = raw_dir / m["file"]
        try:
            if m["kind"] == "pdf":
                title, blocks = extract_pdf(path)
            else:
                title, blocks = extract_html(path.read_bytes())
        except Exception as e:
            log(f"  could not extract {m['url']}: {e}")
            continue
        if not blocks:
            log(f"  no text (scanned PDF or empty page?): {m['url']}")
            continue
        docs.append({
            "doc_id": m["doc_id"], "url": m["url"], "kind": m["kind"],
            "town": m.get("town", ""),
            "category": m.get("category", ""),
            "title": m.get("title") or title or m["url"],
            "blocks": blocks,
        })
    n = write_jsonl(out, docs)
    log(f"extracted {n} documents -> {out}")
    return n
