# LocalLens

Ranked retrieval over official documents from the towns of **Holly Springs** and
**Apex**, NC about roads, greenways, sidewalks, parks, drainage, and construction. You type a question in plain language
and LocalLens returns supporting passages with links back to the source documents.
It ranks passages and does not generate answers.

CS 410 course project: Dylan (collection and preprocessing), Charles (indexing and retrieval).

## Setup

Uses a conda environment with Python 3.13. Packages come from `requirements.txt` via pip,
so that file is the single list of dependencies.

```bash
conda create -n locallens python=3.13 -y
conda activate locallens
pip install -r requirements.txt && pip install -e .
python -m pytest            # 40 tests; the dense test downloads a ~90 MB model once
```

Run `conda activate locallens` in every new terminal before using `python -m locallens`.
A `ModuleNotFoundError` (e.g. `No module named 'nltk'`) means the environment isn't active.

Not using conda? A plain venv works too:
`python3 -m venv .venv && source .venv/bin/activate`, then the same `pip install` line.

## Quick start

The processed corpus (`data/processed/`) is committed, so you don't need to crawl.
After [Setup](#setup):

```bash
python -m locallens index        # builds BM25 + dense indexes (under a minute on a laptop CPU)
python -m locallens search "when will the Holly Springs Road widening be finished"
python -m locallens search "sidewalk projects near schools" -m bm25 --town Apex -k 3
streamlit run app.py             # web demo at http://localhost:8501
python -m locallens evaluate     # reproduces the numbers in Results
```

The first `index` run downloads the ~90 MB sentence-transformers model. In the web demo,
choose an example question or enter your own, select towns and a ranking method, and open
official source links from the result cards. Turn on comparison to inspect the rankings
from every available method. Highlighted terms help you scan the passage evidence; scores
are method-specific retrieval scores, not confidence estimates. LocalLens returns excerpts
and does not generate answers.

## Tutorial video

- [Download the final software-usage tutorial](video/LocalLens-tutorial.mp4)
- [Watch the Illinois Media Space copy](https://mediaspace.illinois.edu/media/t/1_iigned0d)

**AI production disclosure:** Grokbot launched LocalLens and recorded the application
running in real time; the voiceover was AI-generated. The search interactions and results
shown in the video are from the actual running project.

## Pipeline

| Step | Command | Output |
|------|---------|--------|
| 1. Collect | `python -m locallens collect --manual` (hand-saved files) / `python -m locallens collect --follow-pdfs` (crawl `data/seeds.txt`) | `data/raw/` + `meta.jsonl` |
| 2. Extract | `python -m locallens extract` | `data/processed/documents.jsonl` |
| 3. Chunk | `python -m locallens chunk [--size 180 --overlap 40]` | `data/processed/passages.jsonl` |
| 4. Index | `python -m locallens index [--no-dense]` | `indexes/` |
| 2–4 | `python -m locallens build` (skips 2–3 if `data/raw/` is empty) | |
| Search | `python -m locallens search "new greenway connections" -m hybrid-rrf [--town Apex]` | |
| Demo | `streamlit run app.py` | |

### Collecting documents

The corpus comes from public pages on `www.hollyspringsnc.gov` and `www.apexnc.org`,
plus the PDFs they link to (fact sheets, plans, maps). The seed pages in
[data/seeds.txt](data/seeds.txt) were picked by hand from each town's `sitemap.xml`
and tagged with a category (roads, sidewalks, greenways, parks, stormwater,
utilities, transit, planning).

```bash
python -m locallens collect --follow-pdfs --max-pdfs 4 --max-pdfs-total 120
```

The crawl on 2026-11-13 fetched 182 files (103 pages, 79 PDFs). After dropping
image-only map PDFs, pages with no text, and duplicates, the corpus has **166
documents (99 Apex, 67 Holly Springs) and 4,912 passages**. Long master plans
dominate the passage count; the largest contributes 804 passages.

**Access rules.** The crawler fetches and obeys each host's `robots.txt` and
honors `Crawl-delay`, which is 10 seconds on both town sites. It waits at least
2 seconds between requests to any host, identifies itself in its User-Agent, and
skips any host whose `robots.txt` request returns 401/403/5xx. Both sites'
`robots.txt` files also have a separate group for AI-training and SEO crawlers
(GPTBot, ClaudeBot, CCBot, ...). Our crawler is not one of those and falls under
the general `User-agent: *` rules.

We first targeted Cary and also checked Raleigh. Both `www.carync.gov` (Akamai)
and `raleighnc.gov` (Cloudflare) return HTTP 403 to all automated clients, even
for `robots.txt`, so we did not crawl them.

Documents can also be added by hand through `data/manual/manifest.csv`
(see [data/manual/README.md](data/manual/README.md)) and imported with
`python -m locallens collect --manual`. Each document is tagged with its town,
taken from the host or from the manifest's optional `town` column.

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
   into `eval/qrels.tsv`. You can re-run `pool` safely because it pre-fills labels that already exist.
4. `python -m locallens evaluate -k 5 10` reports P@k, MRR, nDCG@k (gain 2^rel − 1),
   and Recall@k for each method, plus `judged@k` and a paired permutation-test p-value
   against BM25. Results go to `results/summary.csv` and `results/per_query.csv`.

Passages not judged count as non-relevant. Use `judged@k` to decide whether Recall@k
can be trusted: if it is well below 1.0 for a method, its recall is underestimated.
Qrels are tied to passage IDs, so changing `--size` or `--overlap`, or the document
set, means you must re-pool and re-label.

## Results

25 resident queries, 470 pooled passages (top 10 from each method), all judged by
hand: 184 highly relevant, 144 partially relevant, 142 not relevant. Every method has
judged@10 = 1.000, so no score is deflated by unjudged passages. Full numbers are in
[results/summary.csv](results/summary.csv) and [results/per_query.csv](results/per_query.csv).

| method        | MRR   | P@5   | nDCG@5 | P@10  | nDCG@10 | R@10  | p (nDCG@10 vs BM25) |
|---------------|-------|-------|--------|-------|---------|-------|---------------------|
| bm25          | 0.927 | 0.808 | 0.663  | 0.732 | 0.711   | 0.610 | —                   |
| dense         | 0.858 | 0.752 | 0.596  | 0.696 | 0.644   | 0.592 | 0.210               |
| hybrid-rrf    | 0.923 | **0.832** | **0.704** | **0.764** | **0.745** | **0.630** | 0.388 |
| hybrid-linear | **0.953** | **0.832** | 0.702 | 0.752 | 0.742 | 0.617 | 0.325          |

- Both hybrids beat BM25 on average, but no difference is significant at p < 0.05
  with 25 queries.
- Per query, hybrid-rrf beats BM25 on 11 queries and loses on 14 (hybrid-linear:
  11 wins, 2 ties, 12 losses). The higher mean comes from a few large wins.
- The large wins are natural-language questions: q04 *new greenway connections planned in Holly Springs* (+0.55
  nDCG@10), q17 *downtown streetscape and parking changes* (+0.31), q09 *who do I
  contact about flooding or drainage in my yard* (+0.31).
- BM25 does best on keyword-style and plan-title queries: q20 *parks recreation and
  greenways master plan goals* (−0.20 for hybrid-rrf), q21 *bike lanes and biking
  routes* (−0.17), q23 *long range comprehensive plan for growth* (−0.16).
- Dense alone is the weakest method (9 wins, 16 losses against BM25). It struggles with
  proper nouns such as *Apex Peakway* (q03: 0.128 vs 0.585).

Recall@k is measured against the pooled relevant set, so it is an upper bound on
true recall.

## Implementation

Data flows `collect → extract → chunk → index → search`, one module per stage, with
JSONL files between stages so each step can be re-run on its own. Paths and settings
live in [locallens/config.py](locallens/config.py); [cli.py](locallens/cli.py) wires the
stages to `python -m locallens <command>`.

| Module | What it does |
|---|---|
| [collect.py](locallens/collect.py) | `PoliteSession` checks `robots.txt`, enforces the crawl delay, and fetches pages. `crawl` visits the seeds, interleaving hosts, and follows linked PDFs / `DocumentCenter` files on the same host. Files are saved to `data/raw/` under a hash of the URL, with metadata (URL, title, category, town, type) in `meta.jsonl`. `import_manual` adds hand-saved files from `data/manual/`. |
| [extract.py](locallens/extract.py) | `extract_html` keeps the page's main content, drops menus/footers/banners, and splits the text into blocks by heading. `extract_pdf` extracts text page by page with pypdf. `extract_all` writes `documents.jsonl` and skips empty files and exact duplicates (by content hash). |
| [chunk.py](locallens/chunk.py) | `chunk_document` splits each document into 180-word windows with 40 words of overlap, staying inside a section where possible. Passage IDs are `<doc_id>-NNNN`; `source_link` adds `#page=N` for PDFs. |
| [textutil.py](locallens/textutil.py) | Normalization, tokenization (Porter stemming, a built-in stopword list), and JSONL helpers. |
| [retrieval/bm25.py](locallens/retrieval/bm25.py) | BM25 from scratch: an inverted index of term → (passage, tf) postings, document lengths, and IDF; `scores` accumulates the BM25 formula over the query terms' postings. |
| [retrieval/dense.py](locallens/retrieval/dense.py) | Encodes passages with sentence-transformers into normalized embeddings (`indexes/embeddings.npy`); a query is scored by dot product (cosine). Loads the model from the local cache first, so searches work offline. |
| [retrieval/hybrid.py](locallens/retrieval/hybrid.py) | `rrf` (Reciprocal Rank Fusion) and `linear` (min-max normalized weighted sum) fuse the top 100 from BM25 and dense. |
| [search.py](locallens/search.py) | `build_indexes` indexes title + section + text of every passage. `Searcher` loads the indexes once and serves `search(query, method, k, towns)`, returning `Hit`s with title, section, text, and link. |
| [evaluate.py](locallens/evaluate.py), [metrics.py](locallens/metrics.py) | Blind pooling, label import, and P@k / R@k / MRR / nDCG@k / judged@k with a paired permutation test. |
| [app.py](app.py) | Streamlit UI on top of `Searcher`: method and town selection, highlighting of query terms, compare mode. |

Tests in [tests/](tests/) cover each stage, plus an end-to-end run on a small fictional corpus
in `tests/fixtures/`.

## Layout

```
locallens/   collect.py extract.py chunk.py search.py evaluate.py metrics.py cli.py
             retrieval/{bm25,dense,hybrid}.py
app.py       Streamlit demo
data/        seeds.txt, manual/, processed/ (tracked); raw/ (generated by collect)
eval/        queries.tsv, pool.csv, qrels.tsv
results/     summary.csv, per_query.csv (from `evaluate`)
docs/        final_report.md, demo_script.md
tests/       unit tests + end-to-end test on a fictional fixture corpus
```
