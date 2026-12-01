"""Build, save, and load all indexes; one entry point for searching."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from . import config
from .chunk import source_link
from .retrieval.bm25 import BM25
from .retrieval.dense import DenseRetriever
from .retrieval.hybrid import HybridRetriever
from .textutil import read_jsonl

METHODS = ("bm25", "dense", "hybrid-rrf", "hybrid-linear")


def passage_text_for_index(p: dict) -> str:
    """Text that gets indexed for a passage.

    Args:
        p: A passage dict.

    Returns:
        The title, section (if any), and passage text joined by newlines, so
        title and heading words count as evidence.
    """
    return " \n".join(x for x in (p["title"], p.get("section", ""), p["text"]) if x)


def build_indexes(passages_path: Path = config.PASSAGES_FILE, index_dir: Path = config.INDEX_DIR,
                  model_name: str = config.DENSE_MODEL, dense: bool = True, log=print) -> None:
    """Build and save the BM25 and (optionally) dense indexes for all passages.

    Also saves the ordered passage ids so :class:`Searcher` can detect a stale index.

    Args:
        passages_path: Input ``passages.jsonl``.
        index_dir: Output directory for index files.
        model_name: Sentence Transformers model for the dense index.
        dense: If False, build only BM25 (no model download).
        log: Function called with progress messages.

    Returns:
        None.

    Raises:
        SystemExit: If there are no passages.
    """
    passages = list(read_jsonl(passages_path))
    if not passages:
        raise SystemExit(f"no passages in {passages_path}; run collect/extract/chunk first")
    texts = [passage_text_for_index(p) for p in passages]
    index_dir.mkdir(parents=True, exist_ok=True)
    (index_dir / "passage_ids.json").write_text(json.dumps([p["passage_id"] for p in passages]))

    log(f"BM25 over {len(texts)} passages")
    BM25().fit(texts).save(index_dir / "bm25.pkl")
    if dense:
        log(f"embedding with {model_name}")
        DenseRetriever(model_name).fit(texts).save(index_dir)
    log(f"indexes written to {index_dir}")


@dataclass
class Hit:
    """One search result.

    Attributes:
        rank: 1-based position in the result list.
        score: The retrieval method's score (scales differ between methods).
        passage: The passage dict from ``passages.jsonl``.
    """

    rank: int
    score: float
    passage: dict

    @property
    def link(self) -> str:
        """Link to the passage's source document.

        Returns:
            The source URL, with ``#page=N`` for PDF passages.
        """
        return source_link(self.passage)


class Searcher:
    """Loads the passages and indexes once and runs queries with any method."""

    def __init__(self, index_dir: Path = config.INDEX_DIR,
                 passages_path: Path = config.PASSAGES_FILE,
                 alpha: float = 0.5, rrf_c: int = 60):
        """Load passages and every available index.

        Hybrid methods are available only if a dense index was built.

        Args:
            index_dir: Directory written by :func:`build_indexes`.
            passages_path: The ``passages.jsonl`` the indexes were built from.
            alpha: Dense weight for ``hybrid-linear``.
            rrf_c: Damping constant for ``hybrid-rrf``.

        Raises:
            SystemExit: If the passages have changed since indexing.
        """
        self.passages = list(read_jsonl(passages_path))
        ids = json.loads((index_dir / "passage_ids.json").read_text())
        if ids != [p["passage_id"] for p in self.passages]:
            raise SystemExit("passages changed since indexing; rerun `locallens index`")
        self.bm25 = BM25.load(index_dir / "bm25.pkl")
        self.dense = DenseRetriever.load(index_dir) if (index_dir / "dense.json").exists() else None
        self.retrievers = {"bm25": self.bm25}
        if self.dense is not None:
            self.retrievers["dense"] = self.dense
            self.retrievers["hybrid-rrf"] = HybridRetriever(self.bm25, self.dense, "rrf", rrf_c=rrf_c)
            self.retrievers["hybrid-linear"] = HybridRetriever(self.bm25, self.dense, "linear", alpha=alpha)

    @property
    def methods(self) -> list[str]:
        """Names of the retrieval methods that can be used.

        Returns:
            A subset of ``METHODS``, in the order bm25, dense, hybrid-rrf, hybrid-linear.
        """
        return list(self.retrievers)

    @property
    def towns(self) -> list[str]:
        """Towns present in the corpus.

        Returns:
            Sorted, non-empty town names from the passages.
        """
        return sorted({p.get("town", "") for p in self.passages} - {""})

    def search(self, query: str, method: str = "hybrid-rrf", k: int = 10,
               towns: list[str] | None = None) -> list[Hit]:
        """Run a query with one retrieval method.

        Args:
            query: Natural-language query.
            method: One of :attr:`methods`.
            k: Maximum number of results.
            towns: If given, only return passages from these towns. Filtering
                happens after ranking the full collection, so it does not
                change the relative order of results.

        Returns:
            Up to ``k`` :class:`Hit` objects with ranks starting at 1.

        Raises:
            ValueError: If ``method`` is unavailable.
        """
        if method not in self.retrievers:
            raise ValueError(f"method {method!r} unavailable; choose from {self.methods}")
        retriever = self.retrievers[method]
        if not towns:
            ranked = retriever.search(query, k)
        else:
            wanted = set(towns)
            ranked = [(i, s) for i, s in retriever.search(query, len(self.passages))
                      if self.passages[i].get("town") in wanted][:k]
        return [Hit(r, s, self.passages[i]) for r, (i, s) in enumerate(ranked, start=1)]
