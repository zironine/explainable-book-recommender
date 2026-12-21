"""BookFinder - explainable book retrieval. Run from the project root:

    streamlit run app/app.py
"""
import sys
from pathlib import Path

_APP_DIR = Path(__file__).resolve().parent
for _p in (str(_APP_DIR.parent), str(_APP_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import streamlit as st

st.set_page_config(page_title="BookFinder", page_icon="📚", layout="wide")

from utils.bootstrap import ensure_nltk_data   # noqa: E402

try:
    ensure_nltk_data()    # must run before any `src` import
except RuntimeError as exc:
    st.error(str(exc))
    st.stop()

from components.book_details import render_book_details, render_similar_section, request_similar  # noqa: E402
from components.expert_panel import (render_expert_settings, render_query_analysis,   # noqa: E402
                                     render_ranking_explanation)
from components.search_interface import (execute_search, genre_options, render_results,   # noqa: E402
                                         render_search_form)
from components.statistics import render_dataset_statistics, render_index_statistics   # noqa: E402
from utils.load_system import DEFAULT_CONFIG, engine_key, get_data_source, get_engine, load_system   # noqa: E402
from utils.recommendations import cached_similar_books   # noqa: E402
from utils.style import inject_css, render_hero   # noqa: E402

inject_css()

st.session_state.setdefault("view", "search")
st.session_state.setdefault("selected_book", None)
st.session_state.setdefault("search", None)
st.session_state.setdefault("similar_for", None)

# ---------------------------------------------------------------- load system
try:
    books_df, index, tfidf_engine, bm25_engine = load_system()
except Exception as exc:
    st.title("BookFinder")
    st.error("The book collection could not be loaded. Please check that the dataset file exists and is valid.")
    with st.expander("Technical details"):
        st.exception(exc)
    st.stop()

# ---------------------------------------------------------------- sidebar
st.sidebar.title("BookFinder")
expert_mode = st.sidebar.toggle("Expert mode", value=False,
                                help="Show index statistics, query analysis and ranking settings.")
cfg = render_expert_settings() if expert_mode else dict(DEFAULT_CONFIG)

with st.sidebar.expander("How does the search work?"):
    st.markdown(
        "**TF-IDF** favours books that use your words often, especially words that are rare in the "
        "rest of the collection.\n\n"
        "**BM25** works in a similar way, but also keeps very long descriptions from having an unfair advantage.\n\n"
        "Books are matched on their title and their description."
    )


def engine_for(model: str, config: dict):
    return get_engine(index, tfidf_engine, bm25_engine, model, config)


# ---------------------------------------------------------------- header
render_hero("📚 BookFinder", "Discover books through explainable text-based retrieval.")

path, is_sample = get_data_source()
if is_sample:
    st.warning("The full dataset (data/processed/books.csv) was not found, so the 100-book sample is being used.")


# ---------------------------------------------------------------- search page
def search_page() -> None:
    form = render_search_form(genre_options(books_df))

    if form["submitted"]:
        st.session_state["view"] = "search"
        st.session_state["similar_for"] = None
        if not form["query"].strip():
            st.session_state["search"] = None
            st.warning("Please type something to search for.")
        else:
            try:
                engine = engine_for(form["model"], cfg)
                with st.spinner("Searching..."):
                    st.session_state["search"] = execute_search(
                        engine, index, form["query"], form["model"], form["top_k"], form["genre"], cfg)
            except ValueError as exc:      # invalid weights / parameters
                st.session_state["search"] = None
                st.error(f"These settings cannot be used: {exc}")
            except Exception as exc:
                st.session_state["search"] = None
                st.error("Something went wrong while searching. Please try again.")
                with st.expander("Technical details"):
                    st.exception(exc)

    state = st.session_state["search"]

    if st.session_state["view"] == "details" and st.session_state["selected_book"]:
        book_id = st.session_state["selected_book"]
        book = index.documents.get(book_id)
        if book is None:
            st.session_state["view"] = "search"
            st.rerun()
        result = None
        if state:
            result = next((r for r in state["results"] if r["book_id"] == book_id), None)
        render_book_details(book, result, state)

        st.button("Find Similar Books", key="find_similar", type="primary",
                  on_click=request_similar, args=(book_id,))
        if st.session_state["similar_for"] == book_id:
            model = state["model"] if state else "tfidf"
            sim_cfg = state["cfg"] if state else DEFAULT_CONFIG
            sim_engine = engine_for(model, sim_cfg)
            try:
                with st.spinner("Finding books with similar content..."):
                    similar = cached_similar_books(sim_engine, index, engine_key(model, sim_cfg), book_id, 7)
                render_similar_section(similar, model, (sim_cfg["title_weight"], sim_cfg["description_weight"]))
            except Exception as exc:
                st.error("Similar books could not be found for this book.")
                with st.expander("Technical details"):
                    st.exception(exc)
    elif state:
        render_results(state)
    else:
        st.caption("Try a title, a topic or a short description, for example \"a young wizard discovering magical powers\".")


if expert_mode:
    tab_search, tab_data, tab_index, tab_query = st.tabs(
        ["Search", "Dataset statistics", "Index statistics", "Query analysis and ranking"])
    with tab_search:
        search_page()
    with tab_data:
        render_dataset_statistics(books_df, index)
    with tab_index:
        render_index_statistics(books_df, index)
    with tab_query:
        state = st.session_state["search"]
        engine = engine_for(state["model"], state["cfg"]) if state else tfidf_engine
        render_query_analysis(state, engine)
        render_ranking_explanation(state, index, engine)
else:
    search_page()
