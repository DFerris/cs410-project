import math

import pytest

from locallens.metrics import (judged_at_k, ndcg_at_k, paired_permutation_test,
                               precision_at_k, recall_at_k, reciprocal_rank)

QRELS = {"a": 2, "b": 0, "c": 1, "d": 1}   # 3 relevant, "b" judged non-relevant


def test_precision_and_recall():
    ranking = ["b", "a", "x", "c"]
    assert precision_at_k(ranking, QRELS, 2) == 0.5
    assert precision_at_k(ranking, QRELS, 4) == 0.5
    assert recall_at_k(ranking, QRELS, 4) == pytest.approx(2 / 3)


def test_reciprocal_rank():
    assert reciprocal_rank(["x", "b", "c"], QRELS) == pytest.approx(1 / 3)
    assert reciprocal_rank(["x", "y"], QRELS) == 0.0


def test_ndcg_perfect_and_hand_computed():
    assert ndcg_at_k(["a", "c", "d"], QRELS, 3) == pytest.approx(1.0)
    # ranking c, a at k=2: dcg = 1/1 + 3/log2(3); ideal = 3/1 + 1/log2(3)
    expected = (1 + 3 / math.log2(3)) / (3 + 1 / math.log2(3))
    assert ndcg_at_k(["c", "a"], QRELS, 2) == pytest.approx(expected)


def test_judged_fraction():
    assert judged_at_k(["a", "x", "b", "y"], QRELS, 4) == 0.5


def test_permutation_test_detects_consistent_difference():
    assert paired_permutation_test([1.0] * 12, [0.0] * 12) < 0.01
    assert paired_permutation_test([0.5, 0.4], [0.5, 0.4]) == 1.0
