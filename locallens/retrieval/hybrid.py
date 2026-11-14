"""Hybrid ranking that fuses BM25 and dense results.

Two fusion methods:

* ``rrf``    Reciprocal Rank Fusion: score(d) = sum_r 1 / (c + rank_r(d)). Uses only
             ranks, so it needs no score calibration between the two models.
* ``linear`` alpha * minmax(dense) + (1 - alpha) * minmax(bm25), computed over each
             model's top ``depth`` candidates (a candidate missing from one list gets 0
             from that model).
"""

from __future__ import annotations


def _minmax(hits: list[tuple[int, float]]) -> dict[int, float]:
    """Rescale scores in a result list to [0, 1].

    Args:
        hits: ``(passage_index, score)`` pairs.

    Returns:
        A dict mapping passage index to its rescaled score. If all scores are
        equal, every passage gets 1.0.
    """
    if not hits:
        return {}
    vals = [s for _, s in hits]
    lo, hi = min(vals), max(vals)
    if hi - lo < 1e-12:
        return {i: 1.0 for i, _ in hits}
    return {i: (s - lo) / (hi - lo) for i, s in hits}


def rrf(rankings: list[list[tuple[int, float]]], c: int = 60) -> list[tuple[int, float]]:
    """Fuse rankings with Reciprocal Rank Fusion.

    Args:
        rankings: Ranked lists of ``(passage_index, score)``. Only ranks are used.
        c: Damping constant. Larger values flatten the gap between top and lower ranks.

    Returns:
        ``(passage_index, fused_score)`` for every passage in any input list,
        best first (ties broken by passage index).
    """
    fused: dict[int, float] = {}
    for ranking in rankings:
        for rank, (i, _) in enumerate(ranking, start=1):
            fused[i] = fused.get(i, 0.0) + 1.0 / (c + rank)
    return sorted(fused.items(), key=lambda x: (-x[1], x[0]))


def linear(lexical: list[tuple[int, float]], semantic: list[tuple[int, float]],
           alpha: float = 0.5) -> list[tuple[int, float]]:
    """Fuse lexical and semantic results by a weighted sum of min-max scores.

    Args:
        lexical: BM25 results as ``(passage_index, score)``.
        semantic: Dense results as ``(passage_index, score)``.
        alpha: Weight of the dense score; ``1 - alpha`` goes to BM25.

    Returns:
        ``(passage_index, fused_score)`` for every passage in either list,
        best first (ties broken by passage index).
    """
    lx, sm = _minmax(lexical), _minmax(semantic)
    fused = {i: alpha * sm.get(i, 0.0) + (1 - alpha) * lx.get(i, 0.0) for i in set(lx) | set(sm)}
    return sorted(fused.items(), key=lambda x: (-x[1], x[0]))


class HybridRetriever:
    """Retrieves from BM25 and dense, then fuses the two rankings."""

    def __init__(self, bm25, dense, method: str = "rrf", alpha: float = 0.5,
                 depth: int = 100, rrf_c: int = 60):
        """Combine a BM25 and a dense retriever.

        Args:
            bm25: Lexical retriever with ``search(query, k)``.
            dense: Semantic retriever with ``search(query, k)``.
            method: ``"rrf"`` or ``"linear"``.
            alpha: Dense weight for ``"linear"`` fusion.
            depth: Candidates taken from each retriever before fusing.
            rrf_c: Damping constant for ``"rrf"`` fusion.

        Raises:
            ValueError: If ``method`` is not ``"rrf"`` or ``"linear"``.
        """
        if method not in ("rrf", "linear"):
            raise ValueError(f"unknown fusion method {method!r}")
        self.bm25, self.dense = bm25, dense
        self.method, self.alpha, self.depth, self.rrf_c = method, alpha, depth, rrf_c
        self.name = f"hybrid-{method}"

    def search(self, query: str, k: int = 10) -> list[tuple[int, float]]:
        """Retrieve from both models and fuse the results.

        Args:
            query: Natural-language query.
            k: Maximum number of results.

        Returns:
            Up to ``k`` ``(passage_index, fused_score)`` pairs, best first.
        """
        depth = max(self.depth, k)
        lex = self.bm25.search(query, depth)
        sem = self.dense.search(query, depth)
        if self.method == "rrf":
            fused = rrf([lex, sem], c=self.rrf_c)
        else:
            fused = linear(lex, sem, alpha=self.alpha)
        return fused[:k]
