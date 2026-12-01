"""Text normalization and tokenization shared by every stage."""

import json
import re
import unicodedata
from pathlib import Path
from typing import Iterable, Iterator

from nltk.stem import PorterStemmer

_WS = re.compile(r"[ \t\r\f\v]+")
_HYPHEN_BREAK = re.compile(r"(\w)-\n(\w)")
_MANY_NEWLINES = re.compile(r"\n{3,}")
_TOKEN = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")

STOPWORDS = frozenset("""
a about above after again against all am an and any are as at be because been before
being below between both but by can could did do does doing down during each few for
from further had has have having he her here hers herself him himself his how i if in
into is it its itself just me more most my myself no nor not now of off on once only or
other our ours ourselves out over own same she should so some such than that the their
theirs them themselves then there these they this those through to too under until up
very was we were what when where which while who whom why will with would you your
yours yourself yourselves s t
""".split())

_stemmer = PorterStemmer()


def normalize(text: str) -> str:
    """Clean raw extracted text so every stage sees consistent input.

    Applies Unicode NFKC normalization, removes soft hyphens, re-joins words
    hyphenated across line breaks, collapses runs of spaces, strips each line, and
    limits blank lines to one.

    Args:
        text: Raw text from an HTML element or PDF page.

    Returns:
        The normalized text, with leading/trailing whitespace removed.
    """
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("­", "")  # soft hyphen
    text = _HYPHEN_BREAK.sub(r"\1\2", text)
    text = _WS.sub(" ", text)
    text = "\n".join(line.strip() for line in text.split("\n"))
    return _MANY_NEWLINES.sub("\n\n", text).strip()


def tokenize(text: str, stem: bool = True, drop_stopwords: bool = True) -> list[str]:
    """Split text into lowercase word tokens for lexical (BM25) retrieval.

    Args:
        text: Text to tokenize.
        stem: If True, reduce each token with the Porter stemmer
            (e.g. "greenways" -> "greenway").
        drop_stopwords: If True, remove common English words in ``STOPWORDS``.

    Returns:
        Tokens in their original order. Numbers are kept as tokens.
    """
    tokens = _TOKEN.findall(text.lower())
    if drop_stopwords:
        tokens = [t for t in tokens if t not in STOPWORDS]
    if stem:
        tokens = [_stemmer.stem(t) for t in tokens]
    return tokens


def read_jsonl(path: Path) -> Iterator[dict]:
    """Lazily read a JSON Lines file, skipping blank lines.

    Args:
        path: Path to a ``.jsonl`` file.

    Yields:
        One decoded JSON object (dict) per non-empty line.
    """
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def write_jsonl(path: Path, rows: Iterable[dict]) -> int:
    """Write rows to a JSON Lines file, creating parent directories as needed.

    Overwrites any existing file. Non-ASCII characters are written as-is.

    Args:
        path: Destination ``.jsonl`` file.
        rows: Iterable of JSON-serializable dicts.

    Returns:
        The number of rows written.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    return n
