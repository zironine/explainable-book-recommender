"""Search form, search execution and result list."""
from __future__ import annotations

import time

import streamlit as st

from components.book_card import render_book_card
from src.preprocessing.text_processor import preprocess

MODEL_LABELS = {"TF-IDF": "tfidf", "BM25": "bm25"}
ALL_GENRES = "All genres"


def genre_options(books_df) -> list[str]:
    """Individual genre names (a book with 'A|B' counts under both)."""
    return sorted({g for value in books_df["genre"] for g in value.split("|") if g})


def render_search_form(genres: list[str]) -> dict:
    with st.form("search_form"):
        query = st.text_input("Search", key="query_input", label_visibility="collapsed",
                              placeholder="Search for a book, topic, character, or story...")
        c1, c2, c3 = st.columns(3)
        model_label = c1.selectbox("Retrieval model", list(MODEL_LABELS), index=0, key="model_input")
        genre = c2.selectbox("Genre", [ALL_GENRES] + genres, key="genre_input")
        top_k = c3.selectbox("Number of results", [5, 10, 20], index=1, key="topk_input")
        submitted = st.form_submit_button("Search", type="primary")
    return {"submitted": submitted, "query": query, "model": MODEL_LABELS[model_label],
            "genre": genre, "top_k": top_k}


def execute_search(engine, index, query: str, model: str, top_k: int, genre: str, cfg: dict) -> dict:
    """Run one search. The index is never modified. A genre filter is applied to the ranked
    list AFTER retrieval, so the requested number of results can still be filled."""
    state = {"query": query, "model": model, "top_k": top_k, "genre": genre, "cfg": dict(cfg),
             "results": [], "elapsed": 0.0, "n_candidates": 0, "n_before_filter": 0, "no_tokens": False}

    tokens = preprocess(query, use_stopwords=engine.use_stopwords, use_stemming=engine.use_stemming)
    if not tokens:
        state["no_tokens"] = True
        return state

    flags = dict(use_stopwords=engine.use_stopwords, use_stemming=engine.use_stemming)
    candidates = (index.search_documents(query, field="title", **flags)
                  | index.search_documents(query, field="description", **flags))
    state["n_candidates"] = len(candidates)

    filtering = genre != ALL_GENRES
    fetch_k = max(top_k, index.document_count) if filtering else top_k

    start = time.perf_counter()
    ranked = engine.search(query, top_k=fetch_k)
    state["elapsed"] = time.perf_counter() - start     # the search call only

    state["n_before_filter"] = len(ranked)
    if filtering:
        ranked = [r for r in ranked if genre in r["genre"].split("|")]
    state["results"] = [dict(r, model=model) for r in ranked[:top_k]]
    return state


def render_results(state: dict) -> None:
    if state["no_tokens"]:
        st.info("Your search only contains very common words. Try adding more specific keywords.")
        return
    results = state["results"]
    if not results:
        if state["genre"] != ALL_GENRES and state["n_before_filter"] > 0:
            st.info(f"No matching books found in the genre \"{state['genre']}\". "
                    "Try another genre or choose All genres.")
        else:
            st.info("No matching books found. Try different keywords.")
        return

    noun = "book" if len(results) == 1 else "books"
    st.subheader(f"{len(results)} {noun} for \"{state['query']}\"")
    st.caption("Matched terms are shown in their simplified (stemmed) form, for example \"dragons\" becomes \"dragon\".")
    weights = (state["cfg"]["title_weight"], state["cfg"]["description_weight"])
    for rank, result in enumerate(results, start=1):
        render_book_card(result, rank, key_prefix="res", model=state["model"], weights=weights)
