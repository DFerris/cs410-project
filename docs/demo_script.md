# Tutorial Video Script (about 8–10 minutes)

A usage tutorial: install LocalLens, build the index, search from the command line and the
web app, and reproduce the evaluation. Upload to Illinois Media Space.

## Before recording

- Start from a fresh clone in a new folder, so the install steps on screen are real:
  `git clone https://github.com/DFerris/cs410-project.git`
- Make the terminal font large (Cmd +) and the browser zoom about 125%.
- Run each search below once beforehand so you know what comes up.
- Turn on Do Not Disturb.

## 1. What it is (0:00–0:45)

- LocalLens searches official Holly Springs and Apex, NC documents about roads, greenways,
  sidewalks, parks, drainage, and construction.
- You ask in plain language; it returns ranked passages with links to the source page or
  PDF page. It ranks passages and does not generate answers.
- Corpus: 166 documents, 4,912 passages, collected from the two town websites.
- Team: Dylan Ferris and Charles Heley.

## 2. Install (0:45–2:00)

Show the README's Setup section, then run:

```bash
conda create -n locallens python=3.13 -y
conda activate locallens
pip install -r requirements.txt && pip install -e .
python -m pytest
```

- Point out: activate the environment in every new terminal. `No module named ...` means
  it isn't active.
- No conda? `python3 -m venv .venv && source .venv/bin/activate`, then the same pip line.
- Tests should show 40 passed.

## 3. Build the index (2:00–2:45)

```bash
python -m locallens index
```

- The processed corpus is already in the repo (`data/processed/`), so no crawling is needed.
- It builds a BM25 index and dense embeddings in under a minute. The first run downloads
  the ~90 MB sentence-transformers model.

## 4. Search from the command line (2:45–4:15)

```bash
python -m locallens search "when will the Holly Springs Road widening be finished"
```

- Walk through one result: rank and score, town > title > section, the link, the passage.

```bash
python -m locallens search "sidewalk projects near schools" -m bm25 --town Apex -k 3
```

- `-m` picks the method: `bm25`, `dense`, `hybrid-rrf` (default), `hybrid-linear`.
- `--town` limits results to one town (repeat it for both); `-k` sets the number of results.
- `python -m locallens --help` lists all commands.

## 5. Web app (4:15–7:15)

```bash
streamlit run app.py
```

Opens at http://localhost:8501.

1. **Start with an example:** click *Where are new greenway connections planned?* to run a
   real query. Point out the ranked passage cards, highlighted query terms, town · category
   · section metadata, and *Open official source* link.
2. **Try a custom query:** enter *new greenway connections planned in Holly Springs* and
   submit. Explain that LocalLens retrieves source passages rather than generating an
   answer; the linked page is where residents confirm full context.
3. **Sidebar settings:**
   - **Ranking method:** Hybrid · RRF, Hybrid · linear, BM25 · keyword, Semantic · meaning.
   - **Passages per method:** 3 to 25.
   - **Search in:** remove Holly Springs and search *parks bond* to show only Apex results,
     then switch towns.
   - **Dense weight:** only affects Hybrid · linear.
4. **Compare every available method:** tick the comparison checkbox and submit
   *new greenway connections planned in Holly Springs*. BM25's top results are general
   master-plan text. Semantic puts the Greenway Connections page first, and both hybrids
   lead with the Camp Branch Greenway project, a specific planned connection. Mention that
   retrieval scores are specific to each method and should not be compared as confidence.
5. Then search *Apex Peakway construction schedule*. The Apex Peakway North Widening page
   is #4 for BM25 and missing from Semantic's top 10 (its top results are generic "Plans"
   pages), but Hybrid · RRF lifts it to #2: fusion keeps the keyword match.
6. **PDF results:** open a master-plan result. The link jumps to the right PDF page.

## 6. Reproduce the evaluation (7:15–8:30)

```bash
python -m locallens evaluate
```

- 25 resident queries, top 10 from each method pooled and labeled 0/1/2 by hand
  (`eval/queries.tsv`, `eval/qrels.tsv`).
- Show the table: hybrid-rrf has the best nDCG@10 (0.745 vs 0.711 for BM25), and
  hybrid-linear the best MRR (0.953). No difference is significant at p < 0.05.
- Output is written to `results/summary.csv` and `results/per_query.csv`.

## 7. Where things are (8:30–9:15)

- Show the README's Implementation table: collect → extract → chunk → index → search, one
  module per stage, and `app.py` for the web app.
- Optional: `python -m locallens collect --follow-pdfs` re-crawls the sites (polite crawler,
  10 s delay, so 30+ minutes), then `python -m locallens build`.
- The full write-up is `docs/final_report.md`.
