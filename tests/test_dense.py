"""Requires the embedding model (downloaded from Hugging Face on first run)."""

import pytest

pytest.importorskip("sentence_transformers")

from locallens.retrieval.dense import DenseRetriever


@pytest.fixture(scope="module")
def retriever():
    try:
        return DenseRetriever().fit([
            "New bike lanes and a multi-use path along the road",
            "Quarterly budget report for the finance department",
            "Flooding and storm drain upgrades in the neighborhood",
        ], progress=False)
    except OSError as e:  # offline, model not cached
        pytest.skip(f"model unavailable: {e}")


def test_semantic_match_without_shared_words(retriever):
    # "cycling" / "bicycle" never appear verbatim; "water runoff" ~ "flooding/storm drain"
    assert retriever.search("safer cycling infrastructure", k=1)[0][0] == 0
    assert retriever.search("water runoff problems", k=1)[0][0] == 2


def test_save_load_roundtrip(retriever, tmp_path):
    retriever.save(tmp_path)
    loaded = DenseRetriever.load(tmp_path)
    assert loaded.embeddings.shape == retriever.embeddings.shape
