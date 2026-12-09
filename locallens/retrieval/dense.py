"""Semantic retrieval with a Sentence Transformers bi-encoder.

Passages are embedded once (L2-normalized) and stored as a matrix; a query is
scored by cosine similarity (= dot product of unit vectors) against every passage.
Exhaustive search is fine for a corpus of a few thousand passages.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from .. import config

# Hugging Face falls back to copying cache files on Windows when symlinks are
# unavailable. That fallback is supported; silence its repeated warning for
# LocalLens users while still allowing an explicit environment override.
if os.name == "nt":
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")


class DenseRetriever:
    """Bi-encoder retriever: embed passages once, rank by cosine similarity."""

    name = "dense"

    def __init__(self, model_name: str = config.DENSE_MODEL):
        """Create an empty dense retriever; call :meth:`fit` or :meth:`load` first.

        Args:
            model_name: Sentence Transformers model id. The model loads lazily on
                first use.
        """
        self.model_name = model_name
        self._model = None
        self.embeddings = np.zeros((0, 0), dtype=np.float32)

    @property
    def model(self):
        """The Sentence Transformers model, loaded on first access.

        Tries the local cache first, so no network request is made if the model is
        already downloaded.

        Returns:
            A ``SentenceTransformer`` instance.
        """
        if self._model is None:
            from sentence_transformers import SentenceTransformer  # slow import
            try:  # use the cached copy without contacting the Hub
                self._model = SentenceTransformer(self.model_name, local_files_only=True)
            except OSError:
                self._model = SentenceTransformer(self.model_name)
        return self._model

    def _encode(self, texts: list[str], batch_size: int = 64, progress: bool = False) -> np.ndarray:
        """Embed texts as L2-normalized vectors.

        Args:
            texts: Strings to embed.
            batch_size: Encoding batch size.
            progress: If True, show a progress bar.

        Returns:
            A float32 array of shape ``(len(texts), dim)`` with unit-length rows.
        """
        return self.model.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                                 convert_to_numpy=True, show_progress_bar=progress).astype(np.float32)

    def fit(self, texts: list[str], progress: bool = True) -> "DenseRetriever":
        """Embed the whole collection.

        Args:
            texts: One string per passage. List position becomes the passage index.
            progress: If True, show a progress bar.

        Returns:
            ``self``, so calls can be chained.
        """
        self.embeddings = self._encode(texts, progress=progress)
        return self

    def scores(self, query: str) -> np.ndarray:
        """Cosine similarity between a query and every passage.

        Args:
            query: Natural-language query.

        Returns:
            A float32 array with one similarity in [-1, 1] per passage.
        """
        if not len(self.embeddings):
            return np.zeros(0, dtype=np.float32)
        return self.embeddings @ self._encode([query])[0]

    def search(self, query: str, k: int = 10) -> list[tuple[int, float]]:
        """Return the passages most similar to a query.

        Args:
            query: Natural-language query.
            k: Maximum number of results.

        Returns:
            Up to ``k`` ``(passage_index, similarity)`` pairs, best first. Unlike
            BM25, every passage has a score, so exactly ``min(k, N)`` are returned.
        """
        s = self.scores(query)
        k = min(k, len(s))
        if k == 0:
            return []
        top = np.argpartition(-s, k - 1)[:k]
        top = top[np.argsort(-s[top], kind="stable")]
        return [(int(i), float(s[i])) for i in top]

    def save(self, directory: Path) -> None:
        """Save the embedding matrix and model name.

        Args:
            directory: Writes ``embeddings.npy`` and ``dense.json`` here.

        Returns:
            None.
        """
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / "embeddings.npy", self.embeddings)
        (directory / "dense.json").write_text(json.dumps({"model": self.model_name}))

    @classmethod
    def load(cls, directory: Path) -> "DenseRetriever":
        """Load embeddings saved with :meth:`save`. The model itself loads lazily.

        Args:
            directory: Directory containing ``embeddings.npy`` and ``dense.json``.

        Returns:
            The restored :class:`DenseRetriever`.
        """
        info = json.loads((directory / "dense.json").read_text())
        obj = cls(info["model"])
        obj.embeddings = np.load(directory / "embeddings.npy")
        return obj
