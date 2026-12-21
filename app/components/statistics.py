"""Expert dashboard: dataset statistics and index statistics (descriptive only)."""
from __future__ import annotations

import heapq

import numpy as np
import pandas as pd
import streamlit as st

from src.preprocessing.text_processor import preprocess

MAX_POSTINGS_SHOWN = 25


@st.cache_data(show_spinner=False)
def _top_terms(_index, n_docs: int, n: int = 20) -> pd.Series:
    totals = {term: sum(postings.values()) for term, postings in _index.description_index.items()}
    top = heapq.nlargest(n, totals.items(), key=lambda kv: kv[1])
    return pd.Series({t: c for t, c in top}, name="occurrences")


def render_dataset_statistics(books_df: pd.DataFrame, index) -> None:
    st.subheader("Dataset statistics")
    st.caption("These describe the data, not how well the search performs.")

    titles = books_df["title"] if "title" in books_df.columns else pd.Series([""] * len(books_df))
    genres = books_df["genre"].str.split("|").explode()
    raw_words = books_df["description"].str.split().str.len()

    c1, c2, c3 = st.columns(3)
    c1.metric("Total books", f"{len(books_df):,}")
    c2.metric("Genres", genres.nunique())
    c3.metric("Average description length", f"{raw_words.mean():.0f} words")
    c4, c5, c6 = st.columns(3)
    c4.metric("Empty titles", f"{int((titles.str.strip() == '').sum()):,}")
    c5.metric("Empty descriptions", f"{int((books_df['description'].str.strip() == '').sum()):,}")
    c6.metric("Average processed description length", f"{index.description_average_document_length:.1f} terms")

    st.markdown("**Books per genre**")
    st.bar_chart(genres.value_counts())

    st.markdown("**Description length distribution** (processed terms per description)")
    lengths = np.array(list(index.description_document_lengths.values()))
    if lengths.size:
        counts, edges = np.histogram(lengths, bins=min(20, max(1, int(lengths.max()) or 1)))
        labels = [f"{int(lo)}-{int(hi)}" for lo, hi in zip(edges[:-1], edges[1:])]
        st.bar_chart(pd.Series(counts, index=labels, name="books"))

    st.markdown("**Most frequent description terms** (stemmed)")
    st.bar_chart(_top_terms(index, index.document_count))


def render_index_statistics(books_df: pd.DataFrame, index) -> None:
    st.subheader("Index statistics")
    st.caption("The title and description indexes are separate: each has its own postings, "
               "document frequencies, document lengths and average length.")

    c1, c2, c3 = st.columns(3)
    c1.metric("Indexed documents", f"{index.document_count:,}")
    c2.metric("Title vocabulary", f"{len(index.get_vocabulary('title')):,}")
    c3.metric("Description vocabulary", f"{len(index.get_vocabulary('description')):,}")
    c4, c5 = st.columns(2)
    c4.metric("Average title length", f"{index.title_average_document_length:.2f} terms")
    c5.metric("Average description length", f"{index.description_average_document_length:.2f} terms")

    st.markdown("**Inspect a term**")
    word = st.text_input("Enter a word", key="term_inspector", placeholder="for example: dragon")
    stem = st.checkbox("Apply the same preprocessing as the index (stopwords, stemming)", value=True,
                       key="term_inspector_stem")
    if not word.strip():
        return
    terms = preprocess(word) if stem else [word.strip().lower()]
    if not terms:
        st.info("That word is removed by preprocessing (it is a common word). Untick the box to look it up as typed.")
        return
    for term in terms:
        st.markdown(f"Index term: `{term}`")
        cols = st.columns(2)
        for col, field in zip(cols, ("title", "description")):
            with col:
                df_count = index.get_document_frequency(term, field=field)
                st.metric(f"Document frequency ({field})", f"{df_count:,}")
                postings = index.get_postings(term, field=field)
                if not postings:
                    st.caption(f"Not found in the {field} index.")
                    continue
                top = sorted(postings.items(), key=lambda kv: (-kv[1], kv[0]))[:MAX_POSTINGS_SHOWN]
                rows = [{"book_id": b, "title": index.documents[b].get("title", ""), "term frequency": tf}
                        for b, tf in top]
                st.dataframe(pd.DataFrame(rows), hide_index=True)
                if len(postings) > MAX_POSTINGS_SHOWN:
                    st.caption(f"Showing {MAX_POSTINGS_SHOWN} of {len(postings):,} documents.")
