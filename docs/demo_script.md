# Demo Video Script (about 6–8 minutes)

## Before recording

```bash
conda activate locallens
python -m locallens search "test" -m dense -k 1   # warm up the model cache
```

## 1. Intro (0:00–0:45)

- What LocalLens is: plain-language search over Holly Springs and Apex infrastructure
  documents. It returns ranked passages with source links and does not generate answers.
- Why: project information is scattered across town pages and long PDF plans, and the
  towns use different words than residents.
- Team and roles.

## 2. Data (0:45–1:45)

- Show `data/seeds.txt`: 103 hand-picked seed pages with categories.
- Polite crawler: follows `robots.txt`, honors the 10 s crawl delay, uses an identifying
  User-Agent. Cary and Raleigh block all bots (403), which is why we used Holly Springs
  and Apex.
- Corpus: 182 files → 166 documents → 4,912 passages, with PDF page links.

## 3. Live search (1:45–4:30)

1. **Hybrid wins:** compare mode, BM25 vs hybrid-rrf on
   *new greenway connections planned in Holly Springs*.
   BM25 returns general master-plan text. Hybrid surfaces the Greenway Connections
   project page. Click a link to show it opens the source.
2. **Natural-language question:** *who do I contact about flooding or drainage in my yard*,
   using dense or hybrid.
3. **BM25 wins:** compare BM25 vs dense on *Apex Peakway construction schedule*.
   Dense misses the proper noun, BM25 finds it, and hybrid keeps it.
4. **Town filter:** run *parks bond* with only Apex selected, then only Holly Springs.
5. **PDF page link:** open a master-plan result that jumps to `…pdf#page=N`.

## 4. Evaluation (4:30–6:30)

- 25 queries, blind pool of the top 10 from each method, 470 passages labeled 0/1/2 by hand.
- Show the results table. Hybrid-rrf has the best nDCG@10 (0.745 vs 0.711 for BM25), and
  hybrid-linear has the best MRR (0.953).
- The honest takeaway: no difference is significant at p < 0.05. Hybrid wins big on
  question-style queries and loses slightly on keyword and title queries (11 wins, 14 losses).

## 5. Wrap-up (6:30–7:00)

- Limitations: 25 queries, a single November 2026 snapshot, no OCR for maps.
- Future work: a cross-encoder reranker, query-adaptive fusion, per-document diversity.
- Where to find the code and how to run it (README).
