"""End-to-end: manual import -> extract -> chunk -> index -> search -> pool -> label -> evaluate."""

import csv
import shutil
from pathlib import Path

import pytest

from locallens.chunk import chunk_all
from locallens.collect import import_manual
from locallens.evaluate import build_pool, evaluate, import_labels, load_qrels
from locallens.extract import extract_all
from locallens.search import Searcher, build_indexes

FIXTURES = Path(__file__).parent / "fixtures" / "manual"


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("ll")
    manual = tmp / "manual"
    shutil.copytree(FIXTURES, manual)
    raw, docs, passages, idx = tmp / "raw", tmp / "documents.jsonl", tmp / "passages.jsonl", tmp / "idx"
    quiet = lambda *a, **k: None
    assert import_manual(manual, raw, log=quiet) == 4
    assert extract_all(raw, docs, log=quiet) == 4
    chunk_all(docs, passages, log=quiet)
    build_indexes(passages, idx, dense=False, log=quiet)
    return tmp, Searcher(idx, passages)


def test_bm25_finds_the_right_document(built):
    _, s = built
    top = s.search("when will the greenway trail be finished", "bm25", 3)[0]
    assert top.passage["title"] == "Riverbend Greenway Extension"
    assert top.passage["section"] == "Schedule"
    assert top.link == "https://example.org/greenway"


def test_pool_label_evaluate_roundtrip(built):
    tmp, s = built
    queries = {"q1": "greenway trail schedule", "q2": "flooding after rain"}
    pool, qrels = tmp / "pool.csv", tmp / "qrels.tsv"
    build_pool(s, queries, depth=5, out=pool, qrels_path=qrels)

    rows = list(csv.DictReader(open(pool)))
    relevant = {("q1", "Riverbend"), ("q2", "Pine")}
    for r in rows:   # label: relevant iff from the matching document
        r["relevance"] = 2 if (r["query_id"], r["title"].split()[0]) in relevant else 0
    with open(pool, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

    assert import_labels(pool, qrels)[0] == len(rows)
    summary = evaluate(s, queries, load_qrels(qrels), ks=(1, 5), out_dir=tmp / "results")
    bm25 = summary[0]
    assert bm25["method"] == "bm25" and bm25["MRR"] == 1.0 and bm25["judged@1"] == 1.0
    assert (tmp / "results" / "per_query.csv").exists()


def test_town_filter(built):
    _, s = built
    assert s.towns == ["example.org"]           # fixture host is not in config.TOWNS
    assert s.search("greenway", "bm25", 5, towns=["Nowhere"]) == []
    assert s.search("greenway", "bm25", 5, towns=["example.org"])


def test_duplicate_documents_are_dropped(tmp_path):
    manual = tmp_path / "manual"
    shutil.copytree(FIXTURES, manual)
    with open(manual / "manifest.csv", "a") as f:
        f.write("greenway.html,https://example.org/greenway-copy,,greenways\n")
    quiet = lambda *a, **k: None
    import_manual(manual, tmp_path / "raw", log=quiet)
    assert extract_all(tmp_path / "raw", tmp_path / "docs.jsonl", log=quiet) == 4
