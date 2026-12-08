# LocalLens: Ranked Retrieval over Municipal Infrastructure Documents

CS 410 Final Report. Team: Dylan Ferris (dferris2), Charles Heley (cheley2).

## 1. Introduction

Residents who want to know when a road will be widened, where a new greenway is
going, or who handles drainage problems usually have to search across many town web
pages and long PDF plans. Town sites use their own wording ("streetscape", "capital
improvement", "stormwater utility"), while residents ask in everyday language.

LocalLens is a passage-level retrieval system over official infrastructure documents
from Holly Springs and Apex, NC. You type a plain-language question and it returns
ranked passages with links back to the source page or PDF page. It ranks passages and
does not generate answers.

We compare a lexical baseline (BM25), a dense bi-encoder, and two hybrid fusion methods,
evaluated on 25 resident-style queries with graded relevance judgments made by hand.

We picked this problem because in a growing community it's interesting to know how town
improvements and projects will affect one's daily life and what new benefits will be
available throughout the coming years.

## 2. Data Collection

### 2.1 Choosing the towns

We first planned to use Cary, NC. `www.carync.gov` (behind Akamai) returns HTTP 403 to
every automated client, even for `robots.txt`. We treated that as a refusal and did not
try to get around it. Raleigh (`raleighnc.gov`, behind Cloudflare) behaves the same way.
We switched to two nearby towns whose sites allow polite crawling: **Holly Springs**
(`www.hollyspringsnc.gov`) and **Apex** (`www.apexnc.org`). Both run on the CivicPlus
platform.

### 2.2 Crawler

- 103 seed pages (53 Holly Springs, 50 Apex), chosen by hand from each site's
  `sitemap.xml`. Each is tagged with a category: roads, sidewalks, greenways, parks,
  stormwater, utilities, transit, or planning.
- Follows linked PDFs and CivicPlus `/DocumentCenter/View/` documents on the same host
  (up to 4 per page and 120 in total).
- Obeys `robots.txt` and `Crawl-delay` (10 s on both sites), waits at least 2 s between
  requests, sends an identifying User-Agent, and interleaves requests across the two
  hosts.
- The crawl on 2026-11-13 fetched 182 files: 103 HTML pages and 79 PDFs.

### 2.3 Extraction and cleaning

- **HTML:** we keep the main content region and drop site chrome (menus, footers,
  breadcrumbs). On CivicPlus listing pages the real content sits inside widgets that a
  naive "drop nav/menu" rule deletes. We fixed this by applying narrow boilerplate hints
  only inside the main region, and by keeping `<nav>` blocks that contain paragraphs.
  Section headings come from `h2`–`h4` and CivicPlus `widgetTitle` elements.
- **PDF:** we extract text page by page with pypdf and keep page numbers so results can
  link to `…pdf#page=N`.
- **Deduplication:** identical PDFs reachable from several URLs are removed by content
  hash. Image-only map PDFs and pages with no text are dropped.

**Final corpus:** 166 documents (99 Apex, 67 Holly Springs) and 4,912 passages. Long
master plans dominate the passage count; the largest document contributes 804 passages.

### 2.4 Passages

Documents are split into overlapping windows of 180 words with a 40-word overlap. Windows
stay inside section boundaries where possible. Each passage keeps its town, title,
section, and source link. The indexed text is title + section + passage text.

## 3. Retrieval Methods

| Method                  | Description                                                                                                         |
| ----------------------- | ------------------------------------------------------------------------------------------------------------------- |
| **bm25**          | Okapi BM25 (k1 = 1.2, b = 0.75), written from scratch with an inverted index, Porter stemming, and stopword removal |
| **dense**         | `sentence-transformers/multi-qa-MiniLM-L6-cos-v1` bi-encoder; cosine similarity over all passage embeddings       |
| **hybrid-rrf**    | Reciprocal Rank Fusion of each model's top 100: score = Σ 1 / (60 + rank)                                          |
| **hybrid-linear** | α · minmax(dense) + (1 − α) · minmax(bm25) over the top 100, with α = 0.5                                     |

All methods can filter by town. We chose the dense model because it was trained for
question → passage retrieval and is small enough (about 90 MB) to run on a laptop CPU.

## 4. Evaluation Setup

### 4.1 Queries

25 queries written to sound like residents of the two towns. They cover road projects,
greenways, parks, stormwater, utilities, transit, traffic safety, and long-range planning.
They range from keyword-style queries ("stream restoration projects") to natural
questions ("who do I contact about flooding or drainage in my yard"). The full list is
in `eval/queries.tsv`.

### 4.2 Pooling and judgments

For each query we merged the top 10 passages from all four methods into one pool and
shuffled it with a fixed seed. The pooled file does not record which method retrieved
a passage, so labeling was blind to the system. This produced **470 query–passage
pairs**, all judged by hand on a graded scale:

| Grade | Meaning                                                  | Count |
| ----- | -------------------------------------------------------- | ----- |
| 2     | Highly relevant: directly answers the question           | 184   |
| 1     | Partially relevant: on topic, partial or indirect answer | 144   |
| 0     | Not relevant                                             | 142   |

The number of relevant passages (grade ≥ 1) per query ranges from 3 to 22.

We graded passages based on the correct town being named, the document noting relevant years
and project areas, and if the passage was more than just a data dump. We compared the
question specifics to the retrieved passage to make sure a generalized retrieval wasn't scored
too highly.

### 4.3 Metrics

P@k, Recall@k, MRR, and nDCG@k with gain 2^rel − 1, for k = 5 and 10. We also report
judged@k, the share of the top k that has a judgment. For significance we run a paired
permutation test of each method's per-query nDCG@10 against BM25. Unjudged passages
count as non-relevant. Because every method's top 10 is in the pool, judged@10 = 1.0
for all four methods. Recall is computed against the pooled relevant set, so it is an
upper bound on true recall.

## 5. Results

| method        | MRR             | P@5             | nDCG@5          | P@10            | nDCG@10         | R@10            | p (nDCG@10 vs BM25) |
| ------------- | --------------- | --------------- | --------------- | --------------- | --------------- | --------------- | ------------------- |
| bm25          | 0.927           | 0.808           | 0.663           | 0.732           | 0.711           | 0.610           | —                  |
| dense         | 0.858           | 0.752           | 0.596           | 0.696           | 0.644           | 0.592           | 0.210               |
| hybrid-rrf    | 0.923           | **0.832** | **0.704** | **0.764** | **0.745** | **0.630** | 0.388               |
| hybrid-linear | **0.953** | **0.832** | 0.702           | 0.752           | 0.742           | 0.617           | 0.325               |

- Both hybrid methods have the best averages on almost every metric. Hybrid-rrf leads on
  nDCG@10 (+0.034 over BM25), and hybrid-linear leads on MRR.
- Dense retrieval on its own is the weakest method.
- **None of the differences are statistically significant** (all p > 0.2 with 25
  queries).

### 5.1 Per-query comparison (nDCG@10)

| Query                                                           | bm25  | dense | rrf   | linear |
| --------------------------------------------------------------- | ----- | ----- | ----- | ------ |
| q01 when will the Holly Springs Road widening be finished       | 0.755 | 0.847 | 1.000 | 1.000  |
| q02 is Avent Ferry Road being widened                           | 1.000 | 0.815 | 0.951 | 1.000  |
| q03 Apex Peakway construction schedule                          | 0.585 | 0.128 | 0.564 | 0.475  |
| q04 new greenway connections planned in Holly Springs           | 0.259 | 0.611 | 0.812 | 0.636  |
| q05 sidewalk projects near schools in Apex                      | 0.749 | 0.638 | 0.810 | 0.848  |
| q06 which parks are getting improvements from the parks bond    | 0.168 | 0.361 | 0.087 | 0.128  |
| q07 plans for a new park near Avent Ferry and Rex Road          | 0.593 | 0.828 | 0.604 | 0.604  |
| q08 stream restoration projects                                 | 0.927 | 0.729 | 0.937 | 0.927  |
| q09 who do I contact about flooding or drainage in my yard      | 0.390 | 0.801 | 0.699 | 0.640  |
| q10 stormwater utility fee on my bill                           | 0.505 | 0.807 | 0.785 | 0.773  |
| q11 new traffic signals being installed                         | 0.708 | 0.496 | 0.671 | 0.681  |
| q12 roundabout traffic pattern questions                        | 0.851 | 0.521 | 0.717 | 0.869  |
| q13 pedestrian crossing on the Middle Creek greenway            | 0.812 | 0.736 | 0.756 | 0.794  |
| q14 how are transportation projects prioritized and funded      | 0.784 | 0.563 | 0.659 | 0.714  |
| q15 bus or transit service options                              | 0.734 | 0.480 | 0.585 | 0.511  |
| q16 water and sewer line expansion projects                     | 1.000 | 0.851 | 0.954 | 0.954  |
| q17 downtown streetscape and parking changes                    | 0.484 | 0.877 | 0.798 | 0.668  |
| q18 how do I request traffic calming on my street               | 0.941 | 0.745 | 0.861 | 0.848  |
| q19 street resurfacing and sidewalk repair                      | 0.622 | 0.767 | 0.851 | 0.890  |
| q20 parks recreation and greenways master plan goals            | 0.927 | 0.445 | 0.728 | 0.714  |
| q21 bike lanes and biking routes                                | 0.948 | 0.801 | 0.780 | 0.790  |
| q22 NCDOT road projects in Apex                                 | 0.937 | 0.758 | 0.884 | 0.874  |
| q23 long range comprehensive plan for growth                    | 0.700 | 0.412 | 0.535 | 0.712  |
| q24 ADA accessibility improvements for sidewalks and curb ramps | 0.783 | 0.794 | 0.907 | 0.905  |
| q25 new water tower construction                                | 0.605 | 0.295 | 0.678 | 0.597  |

Win/tie/loss against BM25 on nDCG@10: dense 9/0/16, hybrid-rrf 11/0/14,
hybrid-linear 11/2/12.

## 6. Analysis

**The hybrid gain comes from a few queries.** Hybrid-rrf beats BM25 on fewer than half
the queries (11 of 25), yet has the higher mean. A few large wins outweigh many small
losses.

**Dense helps on natural-language questions.** The biggest hybrid
wins:

- q04 *new greenway connections planned in Holly Springs* (BM25 0.259 → rrf 0.812).
  BM25's top results are long master-plan passages that repeat "Holly Springs" and
  "plan". The dense model's top result is the town's *Greenway Connections* project page.
- q09 *who do I contact about flooding or drainage in my yard* (0.390 → 0.699) and
  q10 *stormwater utility fee on my bill* (0.505 → 0.785).
- q17 *downtown streetscape and parking changes* (0.484 → 0.798).

**BM25 wins on keyword and title-like queries.** When the query matches the town's own
terminology or a document title, exact term matching is hard to beat:

- q20 *parks recreation and greenways master plan goals*, q21 *bike lanes and biking
  routes*, q23 *long range comprehensive plan for growth*, q15 *bus or transit service
  options*.
- Proper nouns hurt dense badly: q03 *Apex Peakway construction schedule* scores 0.128
  for dense versus 0.585 for BM25. RRF recovers most of BM25's score here, which shows
  fusion acts as a safety net.

**RRF vs. linear.** The two are nearly tied on nDCG@10. Linear fusion has a higher MRR,
meaning it more often puts a relevant passage at rank 1. RRF is simpler and needs no
score normalization or α tuning.

**Hard query.** q06 *which parks are getting improvements from the parks bond* scores
low for every method (best 0.361). Both towns have parks bonds (Holly Springs 2023,
Apex 2017), and the passages that rank highly describe the bond and its funding rather
than listing the specific parks.

**Long documents dominate.** Master plans contribute hundreds of passages each, so a
query that matches general plan vocabulary can fill the top 10 with passages from a
single document.

## 7. Limitations

- **Small query set.** With 25 queries, differences of about 0.03 nDCG are not
  statistically significant.
- **Single annotator.** All 470 judgments were made by one person, so inter-annotator
  agreement was not measured.
- **Pool depth 10.** Relevant passages that no method ranked in its top 10 are never
  judged, so recall is overestimated.
- **Snapshot.** The corpus is a single crawl from November 2026. Town project pages
  change often, and answers can go stale.
- **Coverage.** The corpus covers two towns and about 166 documents. Image-only map
  PDFs are excluded because we do not run OCR.
- **Untuned parameters.** BM25 parameters, chunk size, and α were not tuned.

## 8. Future Work

- Add a cross-encoder reranker on top of the hybrid top 50.
- Adapt the fusion: weight dense higher for question-style queries and BM25 higher for
  keyword queries.
- Diversify results across documents so one master plan cannot fill the top 10.
- Run OCR on image-only maps, and recrawl on a schedule to catch updated project pages.
- Collect more queries and add a second annotator to measure agreement.

## 9. Team Contributions

- **Dylan Ferris (dferris2):** data collection (crawler, seed selection, access-rules handling), extraction and chunking, relevance labeling, evaluation.
- **Charles Heley (cheley2):** indexing and retrieval (BM25, dense, hybrid).

## 10. Reproducing

The processed corpus (`data/processed/`) is in the repository, so the results can be
reproduced without crawling:

```bash
conda create -n locallens python=3.13 -y && conda activate locallens
pip install -r requirements.txt && pip install -e .
python -m locallens index
python -m locallens evaluate -k 5 10
streamlit run app.py
```

To collect a new snapshot instead, run
`python -m locallens collect --follow-pdfs --max-pdfs 4 --max-pdfs-total 120` and then
`python -m locallens build`. A new crawl may fetch different documents than our November
2026 snapshot. Passage IDs can then change, and the existing qrels will no longer line up
with the passages.

## References

- Robertson, S., & Zaragoza, H. (2009). The Probabilistic Relevance Framework: BM25 and Beyond. *Foundations and Trends in Information Retrieval*.
- Cormack, G. V., Clarke, C. L. A., & Büttcher, S. (2009). Reciprocal Rank Fusion outperforms Condorcet and individual rank learning methods. *SIGIR*.
- Reimers, N., & Gurevych, I. (2019). Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks. *EMNLP*.
- Järvelin, K., & Kekäläinen, J. (2002). Cumulated gain-based evaluation of IR techniques. *ACM TOIS*.
