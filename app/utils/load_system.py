"""Dataset loading, index building and engine creation (all cached)."""
from __future__ import annotations

import os
from pathlib import Path

import streamlit as st

from src.data.loader import load_books
from src.indexing.inverted_index import InvertedIndex
from src.retrieval.search_engine import SearchEngine
from utils.bootstrap import ROOT

DEFAULT_TITLE_WEIGHT = 0.6
DEFAULT_DESCRIPTION_WEIGHT = 0.4
DEFAULT_K1, DEFAULT_K2, DEFAULT_B = 1.5, 100.0, 0.75

DEFAULT_CONFIG = {
    "title_weight": DEFAULT_TITLE_WEIGHT,
    "description_weight": DEFAULT_DESCRIPTION_WEIGHT,
    "k1": DEFAULT_K1,
    "k2": DEFAULT_K2,
    "b": DEFAULT_B,
}


def get_data_source() -> tuple[Path, bool]:
    """Return (csv path, is_sample). Uses data/processed/books.csv, or the path in the
    BOOKFINDER_DATA environment variable, and falls back to the 100-book sample."""
    env = os.environ.get("BOOKFINDER_DATA")
    if env:
        return Path(env), False
    full = ROOT / "data" / "processed" / "books.csv"
    if full.exists():
        return full, False
    return ROOT / "data" / "sample" / "books_sample.csv", True


@st.cache_resource(show_spinner="Loading books and building the search index (first start only)...")
def load_system():
    """Load the dataset, build the two inverted indexes once, create the default engines."""
    path, _ = get_data_source()
    books_df = load_books(str(path))
    books = books_df.to_dict(orient="records")

    index = InvertedIndex()
    index.build_index(books)

    tfidf_engine = SearchEngine(
        index, model="tfidf",
        title_weight=DEFAULT_TITLE_WEIGHT, description_weight=DEFAULT_DESCRIPTION_WEIGHT,
    )
    bm25_engine = SearchEngine(
        index, model="bm25",
        title_weight=DEFAULT_TITLE_WEIGHT, description_weight=DEFAULT_DESCRIPTION_WEIGHT,
    )
    return books_df, index, tfidf_engine, bm25_engine


@st.cache_resource(show_spinner=False, max_entries=16)
def _build_engine(_index, model, title_weight, description_weight, k1, k2, b):
    # The index is passed with a leading underscore so Streamlit does not hash it.
    # Only the engine is rebuilt; the inverted index is never touched.
    return SearchEngine(
        _index, model=model,
        title_weight=title_weight, description_weight=description_weight,
        k1=k1, k2=k2, b=b,
    )


def get_engine(index, tfidf_engine, bm25_engine, model, cfg):
    """Return the engine for `model` ('tfidf' / 'bm25') and the given settings.
    Default settings reuse the engines made at start-up; others are created on demand
    from the existing index."""
    tw = round(float(cfg["title_weight"]), 2)
    dw = round(float(cfg["description_weight"]), 2)
    k1, k2, b = float(cfg["k1"]), float(cfg["k2"]), float(cfg["b"])
    if model == "tfidf":
        k1, k2, b = DEFAULT_K1, DEFAULT_K2, DEFAULT_B   # BM25 settings do not affect TF-IDF
    if (tw, dw, k1, k2, b) == (
        DEFAULT_TITLE_WEIGHT, DEFAULT_DESCRIPTION_WEIGHT, DEFAULT_K1, DEFAULT_K2, DEFAULT_B
    ):
        return tfidf_engine if model == "tfidf" else bm25_engine
    return _build_engine(index, model, tw, dw, k1, k2, b)


def engine_key(model, cfg) -> tuple:
    """Hashable summary of an engine's settings (used as a cache key)."""
    return (model, round(float(cfg["title_weight"]), 2), round(float(cfg["description_weight"]), 2),
            float(cfg["k1"]), float(cfg["k2"]), float(cfg["b"]))
