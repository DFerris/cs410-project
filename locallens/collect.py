"""Collect source documents.

Two routes, both writing into data/raw/ with one metadata row per file in meta.jsonl:

1. ``crawl`` — fetch seed URLs (and optionally the PDFs they link to) while obeying
   robots.txt, honoring Crawl-delay, rate limiting, and identifying ourselves.
   A host that refuses robots.txt with 401/403 is treated as disallowing everything.
2. ``import_manual`` — copy documents that team members saved by hand from a browser,
   described in data/manual/manifest.csv (columns: file,url,title,category).
"""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
import time
import urllib.robotparser
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urljoin, urldefrag, urlparse

import requests
from bs4 import BeautifulSoup

from . import config


def doc_id_for(url: str) -> str:
    """Derive a stable document id from a URL.

    Args:
        url: The document's canonical source URL.

    Returns:
        The first 12 hex characters of the URL's SHA-1 hash.
    """
    return hashlib.sha1(url.encode("utf-8")).hexdigest()[:12]


def _now() -> str:
    """Current UTC time for provenance metadata.

    Returns:
        An ISO-8601 timestamp with second precision, e.g. ``2026-11-13T22:40:00+00:00``.
    """
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _kind(content_type: str, url: str) -> str | None:
    """Decide whether a fetched resource is a PDF, an HTML page, or unsupported.

    Args:
        content_type: The response's ``Content-Type`` header (may be empty).
        url: The resource URL, used as a fallback via its ``.pdf`` extension.

    Returns:
        ``"pdf"``, ``"html"``, or None for types we cannot extract text from
        (images, Word documents, spreadsheets, ...).
    """
    ct = content_type.lower()
    if "pdf" in ct or (not ct and urlparse(url).path.lower().endswith(".pdf")):
        return "pdf"
    if not ct or "html" in ct:
        return "html"
    return None


def town_for(url: str) -> str:
    """Name of the municipality that publishes a URL.

    Args:
        url: A document URL.

    Returns:
        The town from ``config.TOWNS`` for the URL's host, or the bare host
        name if it is not listed.
    """
    host = urlparse(url).netloc.lower()
    return config.TOWNS.get(host, config.TOWNS.get(host.removeprefix("www."), host))


def interleave_by_host(seeds: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """Reorder seeds round-robin across hosts.

    The crawl delay is per host, so alternating hosts lets one host's delay
    elapse while another is being fetched.

    Args:
        seeds: ``(url, category)`` pairs.

    Returns:
        The same pairs, alternating between hosts and keeping each host's
        original order.
    """
    by_host: dict[str, list[tuple[str, str]]] = {}
    for seed in seeds:
        by_host.setdefault(urlparse(seed[0]).netloc, []).append(seed)
    out, lists = [], list(by_host.values())
    for i in range(max((len(l) for l in lists), default=0)):
        out.extend(l[i] for l in lists if i < len(l))
    return out


def load_meta(path: Path = config.RAW_META) -> dict[str, dict]:
    """Load the raw-document metadata store.

    Args:
        path: Path to ``meta.jsonl``.

    Returns:
        A dict mapping ``doc_id`` to its metadata row, or an empty dict if the
        file does not exist.
    """
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return {r["doc_id"]: r for r in rows}


def save_meta(meta: dict[str, dict], path: Path = config.RAW_META) -> None:
    """Write the raw-document metadata store, replacing the existing file.

    Args:
        meta: Dict mapping ``doc_id`` to its metadata row.
        path: Path to ``meta.jsonl``.

    Returns:
        None.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in meta.values():
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_seeds(path: Path = config.SEEDS_FILE) -> list[tuple[str, str]]:
    """Parse the crawler seed file.

    Each non-comment line is ``URL [category]``; text after ``#`` is ignored.

    Args:
        path: Path to the seed file.

    Returns:
        A list of ``(url, category)`` tuples; category is ``""`` when omitted.
    """
    seeds = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            parts = line.split(maxsplit=1)
            seeds.append((parts[0], parts[1] if len(parts) > 1 else ""))
    return seeds


@dataclass
class PoliteSession:
    """HTTP client that checks robots.txt per host and spaces out requests."""

    user_agent: str = config.USER_AGENT
    min_delay: float = config.MIN_DELAY_SECONDS
    timeout: float = 30.0
    _robots: dict[str, urllib.robotparser.RobotFileParser | None] = field(default_factory=dict)
    _last_hit: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Create the underlying HTTP session and set the User-Agent header.

        Returns:
            None.
        """
        self.http = requests.Session()
        self.http.headers["User-Agent"] = self.user_agent

    def _robots_for(self, url: str) -> urllib.robotparser.RobotFileParser | None:
        """Fetch and cache the robots.txt rules for a URL's host.

        A 401/403/5xx response or a network error is treated as "this host refuses
        crawlers" (more conservative than RFC 9309, which allows crawling on 4xx).
        A 404 or other 4xx means there are no restrictions.

        Args:
            url: Any URL on the host to check.

        Returns:
            A parsed ``RobotFileParser``, or None if the host refuses us entirely.
        """
        p = urlparse(url)
        host = f"{p.scheme}://{p.netloc}"
        if host not in self._robots:
            rp = urllib.robotparser.RobotFileParser(host + "/robots.txt")
            try:
                r = self.http.get(host + "/robots.txt", timeout=self.timeout)
                if r.status_code in (401, 403):
                    self._robots[host] = None
                    return None
                # 404/other 4xx => no restrictions; 5xx => be conservative
                if r.status_code >= 500:
                    self._robots[host] = None
                    return None
                rp.parse(r.text.splitlines() if r.ok else [])
            except requests.RequestException:
                self._robots[host] = None
                return None
            self._robots[host] = rp
        return self._robots[host]

    def allowed(self, url: str) -> bool:
        """Check whether robots.txt permits our User-Agent to fetch a URL.

        Args:
            url: The URL to check.

        Returns:
            True if fetching is allowed; False if disallowed or the host refuses crawlers.
        """
        rp = self._robots_for(url)
        return rp is not None and rp.can_fetch(self.user_agent, url)

    def _wait(self, url: str) -> None:
        """Sleep until enough time has passed since the last request to this host.

        The delay is the larger of ``min_delay`` and the host's robots.txt Crawl-delay.

        Args:
            url: The URL about to be requested.

        Returns:
            None.
        """
        host = urlparse(url).netloc
        rp = self._robots.get(f"{urlparse(url).scheme}://{host}")
        delay = self.min_delay
        if rp is not None:
            delay = max(delay, float(rp.crawl_delay(self.user_agent) or 0))
        elapsed = time.monotonic() - self._last_hit.get(host, 0.0)
        if elapsed < delay:
            time.sleep(delay - elapsed)
        self._last_hit[host] = time.monotonic()

    def get(self, url: str) -> requests.Response | None:
        """Fetch a URL, but only if robots.txt allows it, after the per-host delay.

        Args:
            url: The URL to fetch.

        Returns:
            The ``requests.Response`` (any status code), or None if the fetch is
            not allowed.

        Raises:
            requests.RequestException: On network errors or timeouts.
        """
        if not self.allowed(url):
            return None
        self._wait(url)
        return self.http.get(url, timeout=self.timeout)


def _linked_docs(html: str, base_url: str) -> list[tuple[str, str]]:
    """Find links to documents (PDFs) on an HTML page on the same host.

    Recognizes ``.pdf`` paths and CivicPlus ``/DocumentCenter/View/<id>``
    links, which have no file extension. Their actual type is checked from
    the ``Content-Type`` when fetched.

    Args:
        html: The page's HTML source.
        base_url: The page URL, used to resolve relative links.

    Returns:
        ``(absolute_url, link_text)`` pairs without fragments, de-duplicated,
        in page order. Links to other hosts are dropped.
    """
    soup = BeautifulSoup(html, "lxml")
    host = urlparse(base_url).netloc
    out, seen = [], set()
    for a in soup.find_all("a", href=True):
        href = urldefrag(urljoin(base_url, a["href"]))[0]
        u = urlparse(href)
        is_doc = u.path.lower().endswith(".pdf") or "/documentcenter/view/" in u.path.lower()
        if is_doc and u.netloc == host and href not in seen:
            seen.add(href)
            out.append((href, " ".join(a.get_text(" ").split())))
    return out


def crawl(
    seeds: list[tuple[str, str]],
    follow_pdfs: bool = False,
    max_pdfs_per_page: int = 10,
    max_pdfs_total: int | None = None,
    session: PoliteSession | None = None,
    raw_dir: Path = config.RAW_DIR,
    log=print,
) -> dict[str, int]:
    """Download seed URLs (and optionally the PDFs they link to) into the raw store.

    URLs already present in ``meta.jsonl`` are skipped, so the crawl can be
    resumed. Metadata is saved after each successful download.

    Args:
        seeds: ``(url, category)`` pairs, e.g. from :func:`read_seeds`.
        follow_pdfs: If True, also queue PDFs linked from each seed HTML page
            (one level deep only).
        max_pdfs_per_page: Maximum number of linked documents to queue per seed page.
        max_pdfs_total: Maximum number of linked documents to queue overall
            (None for no limit).
        session: HTTP client to use; a new :class:`PoliteSession` by default.
        raw_dir: Directory to store downloaded files and ``meta.jsonl``.
        log: Function called with progress messages.

    Returns:
        Counts with keys ``fetched``, ``skipped_existing``, ``disallowed``,
        ``failed``, and ``unsupported``.
    """
    session = session or PoliteSession()
    raw_dir.mkdir(parents=True, exist_ok=True)
    meta_path = raw_dir / "meta.jsonl"
    meta = load_meta(meta_path)
    stats = {"fetched": 0, "skipped_existing": 0, "disallowed": 0, "failed": 0, "unsupported": 0}
    queue = [(url, cat, None, "") for url, cat in interleave_by_host(seeds)]
    queued_docs = 0

    while queue:
        url, category, parent, link_text = queue.pop(0)
        doc_id = doc_id_for(url)
        if doc_id in meta:
            stats["skipped_existing"] += 1
            continue
        if not session.allowed(url):
            log(f"  disallowed by robots.txt / host refused: {url}")
            stats["disallowed"] += 1
            continue
        try:
            r = session.get(url)
        except requests.RequestException as e:
            log(f"  error {url}: {e}")
            stats["failed"] += 1
            continue
        if r is None or not r.ok:
            log(f"  HTTP {getattr(r, 'status_code', '?')}: {url}")
            stats["failed"] += 1
            continue

        kind = _kind(r.headers.get("Content-Type", ""), url)
        if kind is None:
            log(f"  unsupported type {r.headers.get('Content-Type')}: {url}")
            stats["unsupported"] += 1
            continue
        path = raw_dir / f"{doc_id}.{kind}"
        path.write_bytes(r.content)
        meta[doc_id] = {
            "doc_id": doc_id, "url": url, "file": path.name, "kind": kind,
            "town": town_for(url), "category": category, "title": link_text,
            "source": "crawl", "parent_url": parent, "retrieved_at": _now(),
        }
        save_meta(meta, meta_path)
        stats["fetched"] += 1
        log(f"  saved {kind}: {url}")

        if follow_pdfs and kind == "html" and parent is None:
            for doc_url, text in _linked_docs(r.text, url)[:max_pdfs_per_page]:
                if max_pdfs_total is not None and queued_docs >= max_pdfs_total:
                    break
                queue.append((doc_url, category, url, text))
                queued_docs += 1
    return stats


def import_manual(
    manual_dir: Path = config.MANUAL_DIR,
    raw_dir: Path = config.RAW_DIR,
    log=print,
) -> int:
    """Copy hand-saved documents listed in ``manifest.csv`` into the raw store.

    The manifest columns are ``file,url,title,category[,town]``; ``file`` is relative to
    ``<manual_dir>/files``. Rows whose file is missing are logged and skipped.

    Args:
        manual_dir: Directory containing ``manifest.csv`` and ``files/``.
        raw_dir: Directory to copy files into and record in ``meta.jsonl``.
        log: Function called with progress messages.

    Returns:
        The number of documents imported (0 if there is no manifest).
    """
    manifest = manual_dir / "manifest.csv"
    if not manifest.exists():
        log(f"no manifest at {manifest}")
        return 0
    raw_dir.mkdir(parents=True, exist_ok=True)
    meta_path = raw_dir / "meta.jsonl"
    meta = load_meta(meta_path)
    n = 0
    with open(manifest, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            src = manual_dir / "files" / row["file"].strip()
            url = row["url"].strip()
            if not src.exists():
                log(f"  missing file: {src}")
                continue
            kind = "pdf" if src.suffix.lower() == ".pdf" else "html"
            doc_id = doc_id_for(url)
            dest = raw_dir / f"{doc_id}.{kind}"
            shutil.copyfile(src, dest)
            meta[doc_id] = {
                "doc_id": doc_id, "url": url, "file": dest.name, "kind": kind,
                "town": (row.get("town") or "").strip() or town_for(url),
                "category": (row.get("category") or "").strip(),
                "title": (row.get("title") or "").strip(),
                "source": "manual", "parent_url": None, "retrieved_at": _now(),
            }
            n += 1
    save_meta(meta, meta_path)
    log(f"imported {n} manual documents")
    return n
