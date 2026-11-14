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
    """Index the title and section alongside the body so they count as evidence."""
    return " \n".join(x for x in (p["title"], p.get("section", ""), p["text"]) if x)


def build_indexes(passages_path: Path = config.PASSAGES_FILE, index_dir: Path = config.INDEX_DIR,
                  model_name: str = config.DENSE_MODEL, dense: bool = True, log=print) -> None:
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
    rank: int
    score: float
    passage: dict

    @property
    def link(self) -> str:
        return source_link(self.passage)


class Searcher:
    def __init__(self, index_dir: Path = config.INDEX_DIR,
                 passages_path: Path = config.PASSAGES_FILE,
                 alpha: float = 0.5, rrf_c: int = 60):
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
        return list(self.retrievers)

    def search(self, query: str, method: str = "hybrid-rrf", k: int = 10) -> list[Hit]:
        if method not in self.retrievers:
            raise ValueError(f"method {method!r} unavailable; choose from {self.methods}")
        return [Hit(r, s, self.passages[i])
                for r, (i, s) in enumerate(self.retrievers[method].search(query, k), start=1)]
