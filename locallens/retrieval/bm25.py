"""Okapi BM25 over an inverted index (implemented directly for transparency).

score(q, d) = sum_{t in q} idf(t) * tf(t,d) * (k1 + 1) / (tf(t,d) + k1 * (1 - b + b * |d| / avgdl))
idf(t)      = ln(1 + (N - df(t) + 0.5) / (df(t) + 0.5))      # Lucene variant, always > 0
"""

from __future__ import annotations

import math
import pickle
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from ..textutil import tokenize


class BM25:
    """Okapi BM25 ranker. See the module docstring for the scoring formula."""

    name = "bm25"

    def __init__(self, k1: float = 1.2, b: float = 0.75):
        """Create an empty BM25 model; call :meth:`fit` before searching.

        Args:
            k1: Term-frequency saturation. Higher values let repeated terms keep
                adding to the score.
            b: Length normalization, from 0 (none) to 1 (full).
        """
        self.k1, self.b = k1, b
        self.postings: dict[str, list[tuple[int, int]]] = {}
        self.idf: dict[str, float] = {}
        self.doc_len = np.zeros(0)
        self.avgdl = 0.0

    def fit(self, texts: list[str]) -> "BM25":
        """Build the inverted index and IDF table for a collection.

        Args:
            texts: One string per passage. List position becomes the passage index.

        Returns:
            ``self``, so calls can be chained.
        """
        postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        lengths = []
        for i, text in enumerate(texts):
            tf = Counter(tokenize(text))
            lengths.append(sum(tf.values()))
            for term, c in tf.items():
                postings[term].append((i, c))
        self.postings = dict(postings)
        self.doc_len = np.asarray(lengths, dtype=np.float32)
        self.avgdl = float(self.doc_len.mean()) if len(lengths) else 0.0
        n = len(texts)
        self.idf = {t: math.log(1 + (n - len(p) + 0.5) / (len(p) + 0.5)) for t, p in postings.items()}
        return self

    def scores(self, query: str) -> np.ndarray:
        """Score every passage against a query.

        Args:
            query: Natural-language query; tokenized like the passages.

        Returns:
            A float32 array of BM25 scores, one per passage (0 where no term matches).
        """
        scores = np.zeros(len(self.doc_len), dtype=np.float32)
        if not len(scores):
            return scores
        norm = self.k1 * (1 - self.b + self.b * self.doc_len / max(self.avgdl, 1e-9))
        for term, qtf in Counter(tokenize(query)).items():
            plist = self.postings.get(term)
            if not plist:
                continue
            ids = np.fromiter((d for d, _ in plist), dtype=np.int64, count=len(plist))
            tf = np.fromiter((c for _, c in plist), dtype=np.float32, count=len(plist))
            scores[ids] += qtf * self.idf[term] * tf * (self.k1 + 1) / (tf + norm[ids])
        return scores

    def search(self, query: str, k: int = 10) -> list[tuple[int, float]]:
        """Return the top-scoring passages for a query.

        Args:
            query: Natural-language query.
            k: Maximum number of results.

        Returns:
            Up to ``k`` ``(passage_index, score)`` pairs, best first. Passages with
            score 0 (no shared terms) are never returned.
        """
        s = self.scores(query)
        k = min(k, int((s > 0).sum()))
        if k == 0:
            return []
        top = np.argpartition(-s, k - 1)[:k]
        top = top[np.argsort(-s[top], kind="stable")]
        return [(int(i), float(s[i])) for i in top]

    def save(self, path: Path) -> None:
        """Pickle the fitted model.

        Args:
            path: Destination file; parent directories are created.

        Returns:
            None.
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self.__dict__, f)

    @classmethod
    def load(cls, path: Path) -> "BM25":
        """Load a model saved with :meth:`save`.

        Args:
            path: The pickle file.

        Returns:
            The restored :class:`BM25` instance.
        """
        obj = cls()
        with open(path, "rb") as f:
            obj.__dict__.update(pickle.load(f))
        return obj
