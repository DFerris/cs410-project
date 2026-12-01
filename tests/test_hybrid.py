import pytest

from locallens.retrieval.hybrid import HybridRetriever, linear, rrf


class Fixed:
    def __init__(self, hits):
        self.hits = hits

    def search(self, query, k):
        return self.hits[:k]


def test_rrf_rewards_documents_ranked_well_by_both():
    a = [(1, 9.0), (2, 8.0), (3, 7.0)]
    b = [(2, 0.9), (3, 0.8), (1, 0.1)]
    assert [i for i, _ in rrf([a, b], c=60)][0] == 2


def test_linear_alpha_extremes_follow_one_model():
    lex = [(1, 10.0), (2, 5.0)]
    sem = [(2, 0.9), (1, 0.2)]
    assert linear(lex, sem, alpha=0.0)[0][0] == 1
    assert linear(lex, sem, alpha=1.0)[0][0] == 2


def test_hybrid_includes_candidates_found_by_only_one_model():
    h = HybridRetriever(Fixed([(1, 3.0)]), Fixed([(5, 0.8)]), method="rrf")
    assert {i for i, _ in h.search("q", k=10)} == {1, 5}


def test_bad_method_rejected():
    with pytest.raises(ValueError):
        HybridRetriever(None, None, method="max")
