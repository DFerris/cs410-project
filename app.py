"""LocalLens: polished Streamlit interface for municipal document search."""

from __future__ import annotations

import html
import re

import streamlit as st

from locallens import config
from locallens.search import Searcher
from locallens.textutil import STOPWORDS

st.set_page_config(
    page_title="LocalLens | Local project search",
    page_icon="🧭",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Colors come from .streamlit/config.toml, which defines a light and a dark
# palette. These styles only use inherited or translucent colors so they read
# well in either theme.
st.markdown(
    """
    <style>
    section[data-testid="stMain"] .block-container {
      max-width: 1220px; padding-top: 4.5rem !important; padding-bottom: 3rem;
    }
    @media (max-width: 640px) {
      section[data-testid="stMain"] .block-container { padding-top: 3.25rem !important; }
    }
    .brand-kicker { color: #2f9473; font-size: .78rem; font-weight: 750;
      letter-spacing: .12em; text-transform: uppercase; margin-bottom: .35rem; }
    .hero-title { color: inherit; font-size: clamp(2.1rem, 4vw, 3.25rem);
      font-weight: 760; line-height: 1.04; letter-spacing: -.045em; margin: 0; }
    .hero-copy { color: inherit; opacity: .78; font-size: 1.08rem; max-width: 740px;
      line-height: 1.6; margin-top: .8rem; }
    .card-head { display: flex; justify-content: space-between; align-items: center;
      gap: .5rem; flex-wrap: wrap; }
    .score { font-size: .78rem; white-space: nowrap; padding: .2rem .7rem;
      border-radius: 999px; background: rgba(47, 148, 115, .14); }
    .score b { font-size: 1.25rem; font-variant-numeric: tabular-nums; font-weight: 700;
      margin-left: .2rem; }
    .compact-title { font-size: 1.05rem; font-weight: 700; line-height: 1.3;
      margin: .35rem 0 .25rem; }
    .eyebrow { color: #2f9473; font-size: .74rem; font-weight: 750;
      letter-spacing: .1em; text-transform: uppercase; }
    .result-text { color: inherit; font-size: .96rem; line-height: 1.65; }
    mark { background: rgba(150, 205, 80, .38); color: inherit; border-radius: 3px;
      padding: 0 .08em; }
    .footer-note { color: inherit; opacity: .7; font-size: .82rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading LocalLens indexes…")
def get_searcher(alpha: float) -> Searcher:
    """Load search indexes once per process."""
    return Searcher(alpha=alpha)


def highlight(text: str, query: str) -> str:
    """Escape passage text and highlight meaningful query terms safely."""
    terms = [
        term
        for term in re.findall(r"[a-z0-9]+", query.lower())
        if term not in STOPWORDS and len(term) > 2
    ]
    escaped = html.escape(text)
    if not terms:
        return escaped
    pattern = re.compile(r"\b(" + "|".join(map(re.escape, terms)) + r")\w*", re.I)
    return pattern.sub(lambda match: f"<mark>{match.group(0)}</mark>", escaped)


def choose_example(query: str) -> None:
    """Place an example query into the search box and run it."""
    st.session_state["query_input"] = query
    st.session_state["run_search"] = True


def render_result(hit, query: str, compact: bool = False) -> None:
    """Render one passage as a source-first evidence card.

    compact uses a smaller title for the narrow columns of the compare view.
    """
    passage = hit.passage
    metadata = [
        value
        for value in (
            passage.get("town"),
            passage.get("category"),
            passage.get("section"),
            f"PDF page {passage['page_start']}" if passage.get("page_start") else None,
        )
        if value
    ]

    with st.container(border=True):
        st.markdown(
            f"<div class='card-head'><span class='eyebrow'>Result {hit.rank:02d}</span>"
            f"<span class='score' title='Retrieval score (only comparable within one method)'>"
            f"score <b>{hit.score:.3f}</b></span></div>",
            unsafe_allow_html=True,
        )
        title = passage.get("title", "Untitled source")
        if compact:
            st.markdown(f"<div class='compact-title'>{html.escape(title)}</div>", unsafe_allow_html=True)
        else:
            st.subheader(title)
        if metadata:
            st.caption("  ·  ".join(metadata))
        st.markdown(
            f"<div class='result-text'>{highlight(passage.get('text', ''), query)}</div>",
            unsafe_allow_html=True,
        )
        st.link_button("Open official source ↗", hit.link, use_container_width=False)


st.markdown("<div class='brand-kicker'>LocalLens · Civic information, found</div>", unsafe_allow_html=True)
st.markdown("<h1 class='hero-title'>Find the project behind your question.</h1>", unsafe_allow_html=True)
st.markdown(
    "<p class='hero-copy'>Search official infrastructure and development documents from "
    "Holly Springs and Apex, North Carolina. LocalLens ranks the passages that match and "
    "links you straight to the town source.</p>",
    unsafe_allow_html=True,
)

if not (config.INDEX_DIR / "passage_ids.json").exists():
    st.warning("Search indexes are not built yet.")
    st.code("python -m locallens build", language="bash")
    st.stop()

with st.sidebar:
    st.markdown("## Search settings")
    alpha = st.slider("Dense weight for Hybrid (linear)", 0.0, 1.0, 0.5, 0.05)
    searcher = get_searcher(alpha)
    labels = {
        "hybrid-rrf": "Hybrid · RRF",
        "hybrid-linear": "Hybrid · linear",
        "bm25": "BM25 · keyword",
        "dense": "Semantic · meaning",
    }
    method = st.radio(
        "Ranking method",
        searcher.methods,
        index=searcher.methods.index("hybrid-rrf") if "hybrid-rrf" in searcher.methods else 0,
        format_func=lambda value: labels.get(value, value),
    )
    k = st.slider("Passages per method", 3, 25, 8)
    towns = st.multiselect("Search in", searcher.towns, default=searcher.towns)
    compare = st.checkbox("Compare every available method")
    st.divider()
    st.markdown("**Corpus at a glance**")
    documents = len({passage["doc_id"] for passage in searcher.passages})
    st.caption(f"{documents:,} official documents · {len(searcher.passages):,} searchable passages")
    st.caption("The system ranks source text; it does not generate answers.")

st.markdown("#### Try a question")
examples = [
    "When will the Holly Springs Road widening be finished?",
    "Where are new greenway connections planned?",
    "Who handles flooding or drainage in my yard?",
]
example_cols = st.columns(len(examples))
for column, example in zip(example_cols, examples):
    with column:
        st.button(
            example,
            key=f"example_{examples.index(example)}",
            on_click=choose_example,
            args=(example,),
            use_container_width=True,
        )

with st.form("search_form", clear_on_submit=False):
    input_col, action_col = st.columns([0.83, 0.17])
    with input_col:
        st.text_input(
            "Your question",
            key="query_input",
            label_visibility="collapsed",
            placeholder="Try a road project, sidewalk, park, drainage issue, or construction question…",
        )
    with action_col:
        submitted = st.form_submit_button("Search documents", type="primary", use_container_width=True)

quick_run = st.session_state.pop("run_search", False)
run_search = submitted or quick_run
query = st.session_state.get("query_input", "").strip()

if run_search and query:
    if not towns:
        st.info("Choose at least one town in Search settings to see results.")
    elif compare:
        st.markdown("### Compare retrieval methods")
        st.caption("Each column ranks passages independently. Scores are only meaningful within their method.")
        columns = st.columns(len(searcher.methods), gap="medium")
        for column, selected_method in zip(columns, searcher.methods):
            with column:
                st.markdown(f"#### {labels[selected_method]}")
                hits = searcher.search(query, selected_method, k, towns)
                st.caption(f"{len(hits)} passages")
                if hits:
                    for hit in hits:
                        render_result(hit, query, compact=True)
                else:
                    st.info("No matching passages.")
    else:
        hits = searcher.search(query, method, k, towns)
        st.markdown("### Ranked passages")
        st.caption(f"{len(hits)} results · {labels[method]} · " + ", ".join(towns))
        if hits:
            for hit in hits:
                render_result(hit, query)
        else:
            st.info("No matching passages. Try a broader phrase or include a project name.")
elif not query:
    st.info("Choose an example or enter a question to search the town documents.")

st.divider()
st.markdown(
    "<p class='footer-note'>LocalLens is a CS 410 course project. Search results are excerpts "
    "from public town documents; check the linked source for full context and current project details.</p>",
    unsafe_allow_html=True,
)
