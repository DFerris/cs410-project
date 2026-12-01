"""LocalLens demo: streamlit run app.py"""

import html
import re

import streamlit as st

from locallens import config
from locallens.search import Searcher
from locallens.textutil import STOPWORDS

st.set_page_config(page_title="LocalLens", page_icon="🔎", layout="wide")


@st.cache_resource(show_spinner="Loading indexes…")
def get_searcher(alpha: float) -> Searcher:
    """Load the searcher once per process (cached by Streamlit).

    Args:
        alpha: Dense weight for hybrid-linear. Changing it reloads the searcher.

    Returns:
        A :class:`~locallens.search.Searcher`.
    """
    return Searcher(alpha=alpha)


def highlight(text: str, query: str) -> str:
    """HTML-escape a passage and wrap query terms in ``<mark>``.

    Matches any word starting with a query term, so "greenway" also highlights
    "greenways". Stopwords and terms of 2 or fewer characters are ignored.

    Args:
        text: Passage text.
        query: The user's query.

    Returns:
        Safe HTML.
    """
    terms = [t for t in re.findall(r"[a-z0-9]+", query.lower()) if t not in STOPWORDS and len(t) > 2]
    out = html.escape(text)
    if terms:
        # match word starts so "greenway" also lights up "greenways"
        pattern = re.compile(r"\b(" + "|".join(map(re.escape, terms)) + r")\w*", re.I)
        out = pattern.sub(lambda m: f"<mark>{m.group(0)}</mark>", out)
    return out


st.title("LocalLens")
st.caption("Search Holly Springs and Apex, NC infrastructure and development documents. "
           "Results are passages from official sources. Open the link to read the full document.")

if not (config.INDEX_DIR / "passage_ids.json").exists():
    st.error("No index found. Run `python -m locallens build` first.")
    st.stop()

with st.sidebar:
    st.header("Settings")
    alpha = st.slider("Dense weight (hybrid-linear)", 0.0, 1.0, 0.5, 0.05)
    searcher = get_searcher(alpha)
    labels = {"hybrid-rrf": "Hybrid (RRF)", "hybrid-linear": "Hybrid (linear)",
              "bm25": "BM25 (keyword)", "dense": "Semantic"}
    default = searcher.methods.index("hybrid-rrf") if "hybrid-rrf" in searcher.methods else 0
    method = st.radio("Ranking", searcher.methods, index=default, format_func=labels.get)
    k = st.slider("Results", 3, 25, 10)
    towns = st.multiselect("Towns", searcher.towns, default=searcher.towns)
    compare = st.checkbox("Compare all methods side by side")
    st.markdown(f"**Corpus:** {len({p['doc_id'] for p in searcher.passages})} documents, "
                f"{len(searcher.passages)} passages")

query = st.text_input("Ask about roads, greenways, sidewalks, parks, drainage, construction…",
                      placeholder="e.g. new greenway connections planned near downtown")


def render(hits, q):
    """Display a list of search results.

    Args:
        hits: :class:`~locallens.search.Hit` objects to show.
        q: The query, used for highlighting.

    Returns:
        None.
    """
    if not hits:
        st.info("No matching passages.")
    for h in hits:
        p = h.passage
        meta = " · ".join(x for x in (
            p.get("town"), p.get("category"), p.get("section"),
            f"page {p['page_start']}" if p.get("page_start") else "") if x)
        st.markdown(f"**{h.rank}. [{html.escape(p['title'])}]({h.link})**  \n"
                    f"<small>{html.escape(meta)} · score {h.score:.3f}</small>",
                    unsafe_allow_html=True)
        st.markdown(f"<div style='margin:0 0 1.2em 0'>{highlight(p['text'], q)}</div>",
                    unsafe_allow_html=True)


if query:
    if compare:
        cols = st.columns(len(searcher.methods))
        for col, m in zip(cols, searcher.methods):
            with col:
                st.subheader(labels[m])
                render(searcher.search(query, m, k, towns), query)
    else:
        render(searcher.search(query, method, k, towns), query)
