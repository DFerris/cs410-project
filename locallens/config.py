"""Project paths and defaults. Everything is relative to the repo root."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RAW_DIR = DATA / "raw"                 # downloaded/copied source files + meta.jsonl
MANUAL_DIR = DATA / "manual"           # hand-saved documents + manifest.csv
PROCESSED_DIR = DATA / "processed"     # documents.jsonl, passages.jsonl
INDEX_DIR = ROOT / "indexes"
EVAL_DIR = ROOT / "eval"
RESULTS_DIR = ROOT / "results"

SEEDS_FILE = DATA / "seeds.txt"
RAW_META = RAW_DIR / "meta.jsonl"
DOCUMENTS_FILE = PROCESSED_DIR / "documents.jsonl"
PASSAGES_FILE = PROCESSED_DIR / "passages.jsonl"

# host -> municipality, used to tag documents (see collect.town_for)
TOWNS = {
    "hollyspringsnc.gov": "Holly Springs",
    "apexnc.org": "Apex",
}

USER_AGENT = "LocalLens-CS410/0.1 (academic project; respects robots.txt)"
MIN_DELAY_SECONDS = 2.0

PASSAGE_WORDS = 180
PASSAGE_OVERLAP = 40

DENSE_MODEL = "sentence-transformers/multi-qa-MiniLM-L6-cos-v1"
