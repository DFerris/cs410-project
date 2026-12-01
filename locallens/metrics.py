"""Ranked-retrieval metrics. ``ranking`` is a list of passage ids (best first);
``qrels`` maps passage id -> graded relevance (0 = not, 1 = partially, 2 = highly).
Unjudged passages count as non-relevant, the standard (pessimistic) convention."""

from __future__ import annotations

import math
import random


def precision_at_k(ranking: list[str], qrels: dict[str, int], k: int) -> float:
    """Fraction of the top ``k`` results that are relevant (relevance > 0).

    Args:
        ranking: Passage ids, best first.
        qrels: Passage id -> graded relevance for one query.
        k: Cutoff. A ranking shorter than ``k`` is padded with non-relevant results.

    Returns:
        Precision in [0, 1].
    """
    return sum(1 for d in ranking[:k] if qrels.get(d, 0) > 0) / k


def recall_at_k(ranking: list[str], qrels: dict[str, int], k: int) -> float:
    """Fraction of all judged-relevant passages that appear in the top ``k``.

    Args:
        ranking: Passage ids, best first.
        qrels: Passage id -> graded relevance for one query.
        k: Cutoff.

    Returns:
        Recall in [0, 1], or 0.0 if the query has no relevant judgments.
    """
    total = sum(1 for r in qrels.values() if r > 0)
    if total == 0:
        return 0.0
    return sum(1 for d in ranking[:k] if qrels.get(d, 0) > 0) / total


def reciprocal_rank(ranking: list[str], qrels: dict[str, int]) -> float:
    """Reciprocal of the rank of the first relevant result.

    Args:
        ranking: Passage ids, best first.
        qrels: Passage id -> graded relevance for one query.

    Returns:
        ``1 / rank`` of the first relevant passage, or 0.0 if none is retrieved.
    """
    for i, d in enumerate(ranking, start=1):
        if qrels.get(d, 0) > 0:
            return 1.0 / i
    return 0.0


def dcg(gains: list[int]) -> float:
    """Discounted cumulative gain using exponential gain.

    Args:
        gains: Relevance grades in ranked order.

    Returns:
        ``sum((2**g - 1) / log2(i + 1))`` over 1-based positions ``i``.
    """
    return sum((2 ** g - 1) / math.log2(i + 1) for i, g in enumerate(gains, start=1))


def ndcg_at_k(ranking: list[str], qrels: dict[str, int], k: int) -> float:
    """Normalized DCG at ``k``: DCG of the ranking divided by DCG of the ideal ranking.

    Args:
        ranking: Passage ids, best first.
        qrels: Passage id -> graded relevance for one query.
        k: Cutoff.

    Returns:
        nDCG in [0, 1], or 0.0 if the query has no relevant judgments.
    """
    ideal = dcg(sorted((r for r in qrels.values() if r > 0), reverse=True)[:k])
    if ideal == 0:
        return 0.0
    return dcg([qrels.get(d, 0) for d in ranking[:k]]) / ideal


def judged_at_k(ranking: list[str], qrels: dict[str, int], k: int) -> float:
    """Fraction of the top ``k`` results that have any relevance judgment.

    Low values mean the other metrics (especially recall) are unreliable for
    this system.

    Args:
        ranking: Passage ids, best first.
        qrels: Passage id -> graded relevance for one query.
        k: Cutoff.

    Returns:
        A fraction in [0, 1], or 0.0 for an empty ranking.
    """
    top = ranking[:k]
    return sum(1 for d in top if d in qrels) / k if top else 0.0


def paired_permutation_test(a: list[float], b: list[float], trials: int = 10000,
                            seed: int = 0) -> float:
    """Two-sided paired permutation (randomization) test for a difference in means.

    Randomly flips the sign of each per-query difference to build the null
    distribution.

    Args:
        a: Per-query scores for system A.
        b: Per-query scores for system B, in the same query order.
        trials: Number of random sign flips.
        seed: RNG seed, for reproducible p-values.

    Returns:
        The p-value, smoothed so it is never 0. Returns 1.0 for empty input.
    """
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
