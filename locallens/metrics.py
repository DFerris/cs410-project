"""Ranked-retrieval metrics. ``ranking`` is a list of passage ids (best first);
``qrels`` maps passage id -> graded relevance (0 = not, 1 = partially, 2 = highly).
Unjudged passages count as non-relevant, the standard (pessimistic) convention."""

from __future__ import annotations

import math
import random


def precision_at_k(ranking: list[str], qrels: dict[str, int], k: int) -> float:
    return sum(1 for d in ranking[:k] if qrels.get(d, 0) > 0) / k


def recall_at_k(ranking: list[str], qrels: dict[str, int], k: int) -> float:
    total = sum(1 for r in qrels.values() if r > 0)
    if total == 0:
        return 0.0
    return sum(1 for d in ranking[:k] if qrels.get(d, 0) > 0) / total


def reciprocal_rank(ranking: list[str], qrels: dict[str, int]) -> float:
    for i, d in enumerate(ranking, start=1):
        if qrels.get(d, 0) > 0:
            return 1.0 / i
    return 0.0


def dcg(gains: list[int]) -> float:
    return sum((2 ** g - 1) / math.log2(i + 1) for i, g in enumerate(gains, start=1))


def ndcg_at_k(ranking: list[str], qrels: dict[str, int], k: int) -> float:
    ideal = dcg(sorted((r for r in qrels.values() if r > 0), reverse=True)[:k])
    if ideal == 0:
        return 0.0
    return dcg([qrels.get(d, 0) for d in ranking[:k]]) / ideal


def judged_at_k(ranking: list[str], qrels: dict[str, int], k: int) -> float:
    """Fraction of the top k that has a judgment. Low values mean the other
    metrics (especially recall) are unreliable for this system."""
    top = ranking[:k]
    return sum(1 for d in top if d in qrels) / k if top else 0.0


def paired_permutation_test(a: list[float], b: list[float], trials: int = 10000,
                            seed: int = 0) -> float:
    """Two-sided p-value for mean(a) != mean(b) over paired per-query scores."""
    diffs = [x - y for x, y in zip(a, b)]
    if not diffs:
        return 1.0
    observed = abs(sum(diffs))
    rng = random.Random(seed)
    hits = sum(
        1 for _ in range(trials)
        if abs(sum(d if rng.random() < 0.5 else -d for d in diffs)) >= observed - 1e-12
    )
    return (hits + 1) / (trials + 1)
