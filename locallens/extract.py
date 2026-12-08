"""Turn raw HTML/PDF files into normalized, structured text.

Each document becomes a list of *blocks* ``{"text", "section", "page"}`` so the
chunker can keep section headings (HTML) and page numbers (PDF) as metadata.
"""

from __future__ import annotations

import hashlib
import logging
import re
from pathlib import Path

from bs4 import BeautifulSoup
from pypdf import PdfReader

from . import config
from .collect import load_meta
from .textutil import normalize, write_jsonl

logging.getLogger("pypdf").setLevel(logging.ERROR)

BOILERPLATE_TAGS = ["script", "style", "noscript", "nav", "header", "footer",
                    "aside", "form", "iframe", "svg", "button"]
# Hints for page chrome *inside* an identified main-content container. Kept narrow
# because CMSs reuse words like "menu" for content widgets (CivicPlus lists child
# projects in <li class="megaMenuItem widgetItem">).
CONTENT_CHROME_HINTS = ("breadcrumb", "skip", "social", "share", "cookie", "alert-bar")
# Broader hints, used only when no main-content container exists and we fall back to <body>.
BOILERPLATE_HINTS = ("nav", "menu", "breadcrumb", "footer", "header", "sidebar",
                     "cookie", "skip", "social", "share", "alert-bar")
HEADINGS = {"h1", "h2", "h3", "h4"}
# Non-heading elements that act as headings, e.g. CivicPlus project-list item titles.
HEADING_CLASSES = ("widgetTitle",)
TEXT_TAGS = HEADINGS | {"p", "li", "td", "th", "dd", "dt", "blockquote", "pre", "figcaption"}


def _is_boilerplate(tag, hints: tuple[str, ...] = BOILERPLATE_HINTS) -> bool:
    """Guess whether an element is navigation, a banner, or other page chrome.

    Args:
        tag: A BeautifulSoup element.
        hints: Substrings that mark chrome when found in the element's id,
            class, or role.

    Returns:
        True if its id, class, or role contains one of ``hints``.
    """
    if tag.attrs is None:
        return False
    attrs = " ".join([tag.get("id") or "", *(tag.get("class") or []), tag.get("role") or ""]).lower()
    return any(h in attrs for h in hints)


def extract_html(raw: bytes) -> tuple[str, list[dict]]:
    """Extract the title and main-content text blocks from an HTML page.

    Removes scripts, nav, headers, footers, and other page chrome, then walks the
    ``<main>``/``role="main"``/``<article>`` element (or ``<body>``). Inside a
    main-content element only narrow chrome hints (breadcrumbs, share links,
    cookie banners) are removed; the broad hints apply only to the ``<body>``
    fallback. Each paragraph, list item,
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
    root = soup.find("main") or soup.find(attrs={"role": "main"}) or soup.find("article")
    hints = CONTENT_CHROME_HINTS
    if root is None:
        root, hints = soup.body or soup, BOILERPLATE_HINTS
    for t in root(BOILERPLATE_TAGS):
        # CMS "subpage" widgets list child projects with descriptions inside <nav>;
        # keep those, drop navs that are bare link lists.
        if not t.decomposed and not (t.name == "nav" and hints is CONTENT_CHROME_HINTS and t.find("p")):
            t.decompose()
    for t in root.find_all(lambda tag: _is_boilerplate(tag, hints)):
        if not t.decomposed:
            t.decompose()

    h1 = root.find("h1")
    if h1 and h1.get_text(strip=True):
        title = normalize(h1.get_text(" "))

    blocks, section = [], ""
    def is_heading_like(tag) -> bool:
        """Match text tags plus divs carrying a heading class.

        Args:
            tag: A BeautifulSoup element.

        Returns:
            True if the element should be visited by the block walk.
        """
        return tag.name in TEXT_TAGS or bool(set(tag.get("class") or []) & set(HEADING_CLASSES))

    for el in root.find_all(is_heading_like):
        # skip containers whose text will be emitted by a nested text tag
        if el.name in ("li", "td", "dd", "blockquote") and el.find(TEXT_TAGS - HEADINGS):
            continue
        text = normalize(el.get_text(" "))
        if not text:
            continue
        if el.name in HEADINGS or el.name not in TEXT_TAGS:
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


_FILE_SUFFIX = re.compile(r"\s*[\(\[]?\b(pdf|docx?)\b[\)\]]?\s*$", re.I)


def clean_title(title: str) -> str:
    """Tidy a document title taken from link text or metadata.

    Args:
        title: Raw title, e.g. ``"Bike Apex Plan (PDF)"``.

    Returns:
        The title with whitespace collapsed and a trailing file-type marker
        such as ``(PDF)``, ``PDF`` or ``[DOC]`` removed.
    """
    title = " ".join((title or "").split())
    return _FILE_SUFFIX.sub("", title).strip(" -–")


def extract_all(raw_dir: Path = config.RAW_DIR, out: Path = config.DOCUMENTS_FILE, log=print) -> int:
    """Extract every document in the raw store into ``documents.jsonl``.

    Documents that fail to parse or yield no text are logged and skipped, as
    are exact duplicates (the same text reached through two URLs, e.g.
    ``/DocumentCenter/View/123`` and ``/DocumentCenter/View/123/Name``); the
    first copy in ``meta.jsonl`` order is kept. A title from the manifest or
    link text takes precedence over the extracted one.

    Args:
        raw_dir: Directory containing raw files and ``meta.jsonl``.
        out: Output ``documents.jsonl`` path (overwritten).
        log: Function called with progress messages.

    Returns:
        The number of documents written.

    Raises:
        FileNotFoundError: If ``raw_dir`` has no ``meta.jsonl`` (nothing has
            been collected), so an existing ``documents.jsonl`` is not wiped.
    """
    if not (raw_dir / "meta.jsonl").exists():
        raise FileNotFoundError(f"{raw_dir / 'meta.jsonl'} not found; run `collect` first")
    meta = load_meta(raw_dir / "meta.jsonl")
    docs, seen = [], {}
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
        digest = hashlib.sha1("\n".join(b["text"] for b in blocks).encode("utf-8")).hexdigest()
        if digest in seen:
            log(f"  duplicate of {seen[digest]}: {m['url']}")
            continue
        seen[digest] = m["url"]
        docs.append({
            "doc_id": m["doc_id"], "url": m["url"], "kind": m["kind"],
            "town": m.get("town", ""),
            "category": m.get("category", ""),
            "title": clean_title(m.get("title") or title) or m["url"],
            "blocks": blocks,
        })
    n = write_jsonl(out, docs)
    log(f"extracted {n} documents -> {out}")
    return n
