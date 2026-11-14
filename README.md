# LocalLens

Ranked retrieval over official Town of Cary, NC documents about roads, greenways,
sidewalks, parks, drainage, and construction. You type a question in plain language
and LocalLens returns supporting passages with links back to the source documents.
It ranks passages and does not generate answers.

CS 410 course project: Dylan (collection and preprocessing), Charles (indexing and retrieval).

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
python -m pytest            # 32 tests; the dense test downloads a ~90 MB model once
```

## Pipeline

| Step | Command | Output |
|------|---------|--------|
| 1. Collect | `python -m locallens collect --manual` (hand-saved files) / `python -m locallens collect --follow-pdfs` (crawl `data/seeds.txt`) | `data/raw/` + `meta.jsonl` |
| 2. Extract | `python -m locallens extract` | `data/processed/documents.jsonl` |
| 3. Chunk | `python -m locallens chunk [--size 180 --overlap 40]` | `data/processed/passages.jsonl` |
| 4. Index | `python -m locallens index [--no-dense]` | `indexes/` |
| 2–4 | `python -m locallens build` | |
| Search | `python -m locallens search "new greenway connections" -m hybrid-rrf` | |
| Demo | `streamlit run app.py` | |

### Collecting documents (please read)

`www.carync.gov` sits behind a CDN that returns **HTTP 403 to every automated client,
including requests for `robots.txt`**. We read that as a refusal of crawlers, so the
crawler skips any host that answers this way, and we do not try to get around it.
Collect Cary documents by hand instead (see [data/manual/README.md](data/manual/README.md)):
save each page or PDF in a browser, put it in `data/manual/files/`, and add a row to
`data/manual/manifest.csv` with its original URL. For other hosts that allow crawling,
add them to `data/seeds.txt`. The crawler obeys `robots.txt` and `Crawl-delay`, waits
at least 2 seconds between requests, and identifies itself in its User-Agent.

## Retrieval methods

- **bm25**: Okapi BM25 (k1=1.2, b=0.75), implemented directly in
  [locallens/retrieval/bm25.py](locallens/retrieval/bm25.py). Uses Porter stemming and stopword removal.
- **dense**: `multi-qa-MiniLM-L6-cos-v1` bi-encoder, scored by cosine similarity
  ([dense.py](locallens/retrieval/dense.py)).
- **hybrid-rrf**: Reciprocal Rank Fusion of the top 100 from each model (c=60).
- **hybrid-linear**: `alpha * minmax(dense) + (1 - alpha) * minmax(bm25)` (`--alpha`, default 0.5).

Each passage is indexed together with its document title and section heading. PDF
results link to the page they came from (`…pdf#page=N`).

## Evaluation

1. Edit the resident queries in [eval/queries.tsv](eval/queries.tsv).
2. `python -m locallens pool --depth 10` writes `eval/pool.csv`, which holds every
   method's top 10 for each query, merged and shuffled so labelers can't tell which
   system found which passage.
3. Fill in the `relevance` column: **0** = not relevant, **1** = partially relevant,
   **2** = highly relevant. Then run `python -m locallens labels` to merge your labels
   into `eval/qrels.tsv`. Splitting the pool between both of us works fine. You can
   re-run `pool` safely because it pre-fills labels that already exist.
4. `python -m locallens evaluate -k 5 10` reports P@k, MRR, nDCG@k (gain 2^rel − 1),
   and Recall@k for each method, plus `judged@k` and a paired permutation-test p-value
   against BM25. Results go to `results/summary.csv` and `results/per_query.csv`.

Passages not judged count as non-relevant. Use `judged@k` to decide whether Recall@k
can be trusted: if it is well below 1.0 for a method, its recall is underestimated.
Qrels are tied to passage IDs, so changing `--size` or `--overlap`, or the document
set, means you must re-pool and re-label.

## Layout

```
locallens/   collect.py extract.py chunk.py search.py evaluate.py metrics.py cli.py
             retrieval/{bm25,dense,hybrid}.py
app.py       Streamlit demo
data/        seeds.txt, manual/ (tracked); raw/, processed/ (generated)
eval/        queries.tsv, pool.csv, qrels.tsv
tests/       unit tests + end-to-end test on a fictional fixture corpus
```
