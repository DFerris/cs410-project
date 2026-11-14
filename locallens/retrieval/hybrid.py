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
    if not hits:
        return {}
    vals = [s for _, s in hits]
    lo, hi = min(vals), max(vals)
    if hi - lo < 1e-12:
        return {i: 1.0 for i, _ in hits}
    return {i: (s - lo) / (hi - lo) for i, s in hits}


def rrf(rankings: list[list[tuple[int, float]]], c: int = 60) -> list[tuple[int, float]]:
    fused: dict[int, float] = {}
    for ranking in rankings:
        for rank, (i, _) in enumerate(ranking, start=1):
            fused[i] = fused.get(i, 0.0) + 1.0 / (c + rank)
    return sorted(fused.items(), key=lambda x: (-x[1], x[0]))


def linear(lexical: list[tuple[int, float]], semantic: list[tuple[int, float]],
           alpha: float = 0.5) -> list[tuple[int, float]]:
    lx, sm = _minmax(lexical), _minmax(semantic)
    fused = {i: alpha * sm.get(i, 0.0) + (1 - alpha) * lx.get(i, 0.0) for i in set(lx) | set(sm)}
    return sorted(fused.items(), key=lambda x: (-x[1], x[0]))


class HybridRetriever:
    def __init__(self, bm25, dense, method: str = "rrf", alpha: float = 0.5,
                 depth: int = 100, rrf_c: int = 60):
        if method not in ("rrf", "linear"):
            raise ValueError(f"unknown fusion method {method!r}")
        self.bm25, self.dense = bm25, dense
        self.method, self.alpha, self.depth, self.rrf_c = method, alpha, depth, rrf_c
        self.name = f"hybrid-{method}"

    def search(self, query: str, k: int = 10) -> list[tuple[int, float]]:
        depth = max(self.depth, k)
        lex = self.bm25.search(query, depth)
        sem = self.dense.search(query, depth)
        if self.method == "rrf":
            fused = rrf([lex, sem], c=self.rrf_c)
        else:
            fused = linear(lex, sem, alpha=self.alpha)
        return fused[:k]
