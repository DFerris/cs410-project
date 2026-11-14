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
    return hashlib.sha1(url.encode("utf-8")).hexdigest()[:12]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _kind(content_type: str, url: str) -> str:
    if "pdf" in content_type.lower() or urlparse(url).path.lower().endswith(".pdf"):
        return "pdf"
    return "html"


def load_meta(path: Path = config.RAW_META) -> dict[str, dict]:
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return {r["doc_id"]: r for r in rows}


def save_meta(meta: dict[str, dict], path: Path = config.RAW_META) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in meta.values():
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_seeds(path: Path = config.SEEDS_FILE) -> list[tuple[str, str]]:
    """Seed file: one ``URL [category]`` per line; ``#`` starts a comment."""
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
        self.http = requests.Session()
        self.http.headers["User-Agent"] = self.user_agent

    def _robots_for(self, url: str) -> urllib.robotparser.RobotFileParser | None:
        """Return a parser, or None meaning 'host refuses us entirely'."""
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
        rp = self._robots_for(url)
        return rp is not None and rp.can_fetch(self.user_agent, url)

    def _wait(self, url: str) -> None:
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
        if not self.allowed(url):
            return None
        self._wait(url)
        return self.http.get(url, timeout=self.timeout)


def _linked_pdfs(html: str, base_url: str) -> list[str]:
    soup = BeautifulSoup(html, "lxml")
    out = []
    for a in soup.find_all("a", href=True):
        href = urldefrag(urljoin(base_url, a["href"]))[0]
        if urlparse(href).path.lower().endswith(".pdf") and href not in out:
            out.append(href)
    return out


def crawl(
    seeds: list[tuple[str, str]],
    follow_pdfs: bool = False,
    max_pdfs_per_page: int = 10,
    session: PoliteSession | None = None,
    raw_dir: Path = config.RAW_DIR,
    log=print,
) -> dict[str, int]:
    """Download seeds (and optionally linked PDFs). Already-collected URLs are skipped."""
    session = session or PoliteSession()
    raw_dir.mkdir(parents=True, exist_ok=True)
    meta_path = raw_dir / "meta.jsonl"
    meta = load_meta(meta_path)
    stats = {"fetched": 0, "skipped_existing": 0, "disallowed": 0, "failed": 0}
    queue = [(url, cat, None) for url, cat in seeds]

    while queue:
        url, category, parent = queue.pop(0)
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
        path = raw_dir / f"{doc_id}.{kind}"
        path.write_bytes(r.content)
        meta[doc_id] = {
            "doc_id": doc_id, "url": url, "file": path.name, "kind": kind,
            "category": category, "title": "", "source": "crawl",
            "parent_url": parent, "retrieved_at": _now(),
        }
        save_meta(meta, meta_path)
        stats["fetched"] += 1
        log(f"  saved {kind}: {url}")

        if follow_pdfs and kind == "html" and parent is None:
            for pdf in _linked_pdfs(r.text, url)[:max_pdfs_per_page]:
                queue.append((pdf, category, url))
    return stats


def import_manual(
    manual_dir: Path = config.MANUAL_DIR,
    raw_dir: Path = config.RAW_DIR,
    log=print,
) -> int:
    """Copy hand-saved files listed in manifest.csv into the raw store."""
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
                "category": (row.get("category") or "").strip(),
                "title": (row.get("title") or "").strip(),
                "source": "manual", "parent_url": None, "retrieved_at": _now(),
            }
            n += 1
    save_meta(meta, meta_path)
    log(f"imported {n} manual documents")
    return n
