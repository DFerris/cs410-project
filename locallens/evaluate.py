"""Evaluation harness.

Workflow:
1. Write resident queries in eval/queries.tsv  (``query_id<TAB>query``).
2. ``pool``   -> eval/pool.csv: the union of every method's top-N passages per query,
               shuffled so labelers cannot tell which system found what.
3. Fill the ``relevance`` column (0/1/2), then ``labels`` -> eval/qrels.tsv.
4. ``evaluate`` -> per-method summary table + per-query CSV in results/.
"""

from __future__ import annotations

import csv
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean

from . import config
from .metrics import (judged_at_k, ndcg_at_k, paired_permutation_test,
                      precision_at_k, recall_at_k, reciprocal_rank)

QUERIES_FILE = config.EVAL_DIR / "queries.tsv"
QRELS_FILE = config.EVAL_DIR / "qrels.tsv"
POOL_FILE = config.EVAL_DIR / "pool.csv"
POOL_FIELDS = ["query_id", "query", "passage_id", "relevance", "title", "section", "link", "text"]


def load_queries(path: Path = QUERIES_FILE) -> dict[str, str]:
    """Read evaluation queries.

    Args:
        path: TSV with ``query_id<TAB>query`` lines; ``#`` lines are comments.

    Returns:
        A dict mapping query id to query text, in file order.
    """
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.startswith("#"):
            qid, query = line.split("\t", 1)
            out[qid.strip()] = query.strip()
    return out


def load_qrels(path: Path = QRELS_FILE) -> dict[str, dict[str, int]]:
    """Read relevance judgments.

    Args:
        path: TSV with ``query_id<TAB>passage_id<TAB>relevance`` lines.

    Returns:
        A dict ``{query_id: {passage_id: relevance}}``; empty if the file is missing.
    """
    qrels: dict[str, dict[str, int]] = defaultdict(dict)
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip() and not line.startswith("#"):
                qid, pid, rel = line.split("\t")
                qrels[qid][pid] = int(rel)
    return dict(qrels)


def build_pool(searcher, queries: dict[str, str], depth: int = 10,
               out: Path = POOL_FILE, seed: int = 410, qrels_path: Path = QRELS_FILE) -> int:
    """Write a CSV of candidate passages to label.

    For each query, takes the union of every method's top ``depth`` passages and
    shuffles them with a fixed seed so labelers cannot tell which system found
    what. Labels already in ``qrels_path`` are filled in.

    Args:
        searcher: A loaded :class:`~locallens.search.Searcher`.
        queries: Query id -> query text.
        depth: Results taken from each method per query.
        out: Output CSV path (overwritten).
        seed: Shuffle seed.
        qrels_path: Existing judgments used to pre-fill the ``relevance`` column.

    Returns:
        The number of rows written.
    """
    from .chunk import source_link
    existing = load_qrels(qrels_path)
    by_id = {p["passage_id"]: p for p in searcher.passages}
    rows = []
    for qid, query in queries.items():
        pids = []
        for method in searcher.methods:
            for hit in searcher.search(query, method, depth):
                if hit.passage["passage_id"] not in pids:
                    pids.append(hit.passage["passage_id"])
        random.Random(f"{seed}-{qid}").shuffle(pids)
        for pid in pids:
            p = by_id[pid]
            prev = existing.get(qid, {}).get(pid)
            rows.append({"query_id": qid, "query": query, "passage_id": pid,
                         "relevance": "" if prev is None else prev,
                         "title": p["title"], "section": p.get("section", ""),
                         "link": source_link(p), "text": p["text"]})
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=POOL_FIELDS)
        w.writeheader()
        w.writerows(rows)
    return len(rows)


def import_labels(pool: Path = POOL_FILE, out: Path = QRELS_FILE) -> tuple[int, int]:
    """Merge a labeled pool CSV into the qrels file.

    New labels override existing ones for the same (query, passage) pair, and
    rows with a blank ``relevance`` are skipped.

    Args:
        pool: Labeled CSV from :func:`build_pool`.
        out: Qrels TSV to update (rewritten in sorted order).

    Returns:
        A ``(labeled, blank)`` tuple of row counts.

    Raises:
        ValueError: If a relevance value is not 0, 1, or 2.
    """
    qrels = load_qrels(out)
    labeled = blank = 0
    with open(pool, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rel = (row.get("relevance") or "").strip()
            if rel == "":
                blank += 1
                continue
            if rel not in ("0", "1", "2"):
                raise ValueError(f"relevance must be 0/1/2, got {rel!r} for {row['passage_id']}")
            qrels.setdefault(row["query_id"], {})[row["passage_id"]] = int(rel)
            labeled += 1
    with open(out, "w", encoding="utf-8") as f:
        f.write("# query_id\tpassage_id\trelevance (0=not, 1=partial, 2=highly relevant)\n")
        for qid in sorted(qrels):
            for pid, rel in sorted(qrels[qid].items()):
                f.write(f"{qid}\t{pid}\t{rel}\n")
    return labeled, blank


def evaluate(searcher, queries: dict[str, str], qrels: dict[str, dict[str, int]],
             ks: tuple[int, ...] = (5, 10), depth: int = 100,
             methods: list[str] | None = None, baseline: str = "bm25",
             out_dir: Path = config.RESULTS_DIR) -> list[dict]:
    """Compute retrieval metrics for each method and write result CSVs.

    Only queries with at least one relevant judgment are scored.

    Args:
        searcher: A loaded :class:`~locallens.search.Searcher`.
        queries: Query id -> query text.
        qrels: Judgments from :func:`load_qrels`.
        ks: Cutoffs for P@k, nDCG@k, R@k, and judged@k.
        depth: Ranking depth retrieved per query (used for MRR).
        methods: Methods to evaluate; all available methods by default.
        baseline: Method the significance test compares against.
        out_dir: Directory for ``summary.csv`` and ``per_query.csv``.

    Returns:
        One dict per method with mean metric values, the number of queries, and
        a permutation-test p-value for nDCG@max(ks) against ``baseline``.

    Raises:
        SystemExit: If no query has any relevant judgment.
    """
    methods = methods or searcher.methods
    judged_q = [q for q in queries if any(r > 0 for r in qrels.get(q, {}).values())]
    if not judged_q:
        raise SystemExit("no queries have relevant judgments yet; label eval/pool.csv first")

    per_query: dict[str, dict[str, dict[str, float]]] = {m: {} for m in methods}
    for m in methods:
        for qid in judged_q:
            ranking = [h.passage["passage_id"] for h in searcher.search(queries[qid], m, depth)]
            qr = qrels[qid]
            row = {"MRR": reciprocal_rank(ranking, qr)}
            for k in ks:
                row[f"P@{k}"] = precision_at_k(ranking, qr, k)
                row[f"nDCG@{k}"] = ndcg_at_k(ranking, qr, k)
                row[f"R@{k}"] = recall_at_k(ranking, qr, k)
                row[f"judged@{k}"] = judged_at_k(ranking, qr, k)
            per_query[m][qid] = row

    metric_names = list(next(iter(per_query[methods[0]].values())))
    summary = []
    for m in methods:
        s = {"method": m, "queries": len(judged_q)}
        for name in metric_names:
            s[name] = mean(per_query[m][q][name] for q in judged_q)
        if baseline in per_query and m != baseline:
            k = max(ks)
            s[f"p(nDCG@{k} vs {baseline})"] = paired_permutation_test(
                [per_query[m][q][f"nDCG@{k}"] for q in judged_q],
                [per_query[baseline][q][f"nDCG@{k}"] for q in judged_q])
        summary.append(s)

    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "per_query.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["method", "query_id", "query", *metric_names])
        for m in methods:
            for q in judged_q:
                w.writerow([m, q, queries[q], *(f"{per_query[m][q][n]:.4f}" for n in metric_names)])
    keys = list(dict.fromkeys(k for s in summary for k in s))
    with open(out_dir / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(summary)
    return summary


def format_table(summary: list[dict]) -> str:
    """Render evaluation summaries as an aligned plain-text table.

    Args:
        summary: Rows returned by :func:`evaluate`.

    Returns:
        The table as a single string, with floats shown to 3 decimals.
    """
    keys = list(dict.fromkeys(k for s in summary for k in s))
    fmt = lambda v: f"{v:.3f}" if isinstance(v, float) else str(v)
    rows = [keys] + [[fmt(s.get(k, "")) for k in keys] for s in summary]
    widths = [max(len(r[i]) for r in rows) for i in range(len(keys))]
    lines = ["  ".join(c.ljust(w) for c, w in zip(r, widths)) for r in rows]
    lines.insert(1, "  ".join("-" * w for w in widths))
    return "\n".join(lines)
