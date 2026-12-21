"""Content-based 'similar books': the existing search engine, queried with a book's
description. No separate recommendation algorithm."""
from __future__ import annotations

import streamlit as st


def find_similar_books(engine, index, book_id, top_k: int = 7) -> list[dict]:
    book = index.documents.get(str(book_id))
    if not book:
        return []
    query = (book.get("description") or "").strip()
    if not query:
        return []
    # ask for one extra result because the book itself will usually rank first
    results = engine.search(query, top_k=top_k + 1)
    return [r for r in results if r["book_id"] != str(book_id)][:top_k]


@st.cache_data(show_spinner=False, max_entries=128)
def cached_similar_books(_engine, _index, engine_key: tuple, book_id: str, top_k: int = 7):
    """Cached per (engine settings, book) so reruns do not recompute the search."""
    return find_similar_books(_engine, _index, book_id, top_k)
