import math

from locallens.retrieval.bm25 import BM25

DOCS = [
    "greenway trail extension along the creek",
    "sidewalk repair on Maple Avenue",
    "stormwater drainage improvements near the greenway",
    "park playground renovation",
]


def test_ranks_matching_documents_and_excludes_non_matching():
    hits = BM25().fit(DOCS).search("greenway trail", k=10)
    assert [i for i, _ in hits] == [0, 2]


def test_matches_hand_computed_score():
    bm = BM25(k1=1.2, b=0.75).fit(["x y y", "x z"])
    # term "y": df=1, N=2, tf=2 in doc 0, |d0|=3, avgdl=2.5
    idf = math.log(1 + (2 - 1 + 0.5) / (1 + 0.5))
    expected = idf * 2 * 2.2 / (2 + 1.2 * (1 - 0.75 + 0.75 * 3 / 2.5))
    assert abs(bm.scores("y")[0] - expected) < 1e-5


def test_save_load_roundtrip(tmp_path):
    bm = BM25().fit(DOCS)
    bm.save(tmp_path / "bm25.pkl")
    assert BM25.load(tmp_path / "bm25.pkl").search("sidewalk") == bm.search("sidewalk")


def test_unknown_query_returns_nothing():
    assert BM25().fit(DOCS).search("zebra") == []
