"""Semantic retrieval with a Sentence Transformers bi-encoder.

Passages are embedded once (L2-normalized) and stored as a matrix; a query is
scored by cosine similarity (= dot product of unit vectors) against every passage.
Exhaustive search is fine for a corpus of a few thousand passages.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .. import config


class DenseRetriever:
    name = "dense"

    def __init__(self, model_name: str = config.DENSE_MODEL):
        self.model_name = model_name
        self._model = None
        self.embeddings = np.zeros((0, 0), dtype=np.float32)

    @property
    def model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer  # slow import
            try:  # use the cached copy without contacting the Hub
                self._model = SentenceTransformer(self.model_name, local_files_only=True)
            except OSError:
                self._model = SentenceTransformer(self.model_name)
        return self._model

    def _encode(self, texts: list[str], batch_size: int = 64, progress: bool = False) -> np.ndarray:
        return self.model.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                                 convert_to_numpy=True, show_progress_bar=progress).astype(np.float32)

    def fit(self, texts: list[str], progress: bool = True) -> "DenseRetriever":
        self.embeddings = self._encode(texts, progress=progress)
        return self

    def scores(self, query: str) -> np.ndarray:
        if not len(self.embeddings):
            return np.zeros(0, dtype=np.float32)
        return self.embeddings @ self._encode([query])[0]

    def search(self, query: str, k: int = 10) -> list[tuple[int, float]]:
        s = self.scores(query)
        k = min(k, len(s))
        if k == 0:
            return []
        top = np.argpartition(-s, k - 1)[:k]
        top = top[np.argsort(-s[top], kind="stable")]
        return [(int(i), float(s[i])) for i in top]

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / "embeddings.npy", self.embeddings)
        (directory / "dense.json").write_text(json.dumps({"model": self.model_name}))

    @classmethod
    def load(cls, directory: Path) -> "DenseRetriever":
        info = json.loads((directory / "dense.json").read_text())
        obj = cls(info["model"])
        obj.embeddings = np.load(directory / "embeddings.npy")
        return obj
