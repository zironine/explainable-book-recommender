"""Expert settings (sidebar) and the query-analysis / ranking-explanation tab."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from components.book_card import display_title
from src.preprocessing.text_processor import apply_stemming, normalize_text, remove_stopwords, tokenize
from utils.load_system import DEFAULT_CONFIG

MODEL_NAMES = {"tfidf": "TF-IDF", "bm25": "BM25"}


def render_expert_settings() -> dict:
    """Sidebar controls. Changing them never rebuilds the index, only creates new engines."""
    st.sidebar.subheader("Expert settings")
    title_w = round(st.sidebar.slider("Title importance", 0.0, 1.0, DEFAULT_CONFIG["title_weight"], 0.05,
                                      key="title_weight_slider"), 2)
    desc_w = round(1.0 - title_w, 2)
    st.sidebar.caption(f"Description importance: {desc_w:.2f} (title + description = 1)")
    with st.sidebar.expander("BM25 parameters"):
        k1 = st.number_input("k1 (document term saturation)", 0.0, 5.0, DEFAULT_CONFIG["k1"], 0.1, key="bm25_k1")
        k2 = st.number_input("k2 (query term saturation)", 0.0, 1000.0, DEFAULT_CONFIG["k2"], 10.0, key="bm25_k2")
        b = st.number_input("b (length normalization)", 0.0, 1.0, DEFAULT_CONFIG["b"], 0.05, key="bm25_b")
        st.caption("These only affect BM25. New settings apply to the next search.")
    return {"title_weight": title_w, "description_weight": desc_w, "k1": k1, "k2": k2, "b": b}


def render_query_analysis(state: dict | None, engine) -> None:
    st.subheader("Query analysis")
    if not state:
        st.info("Run a search first to see how the query is processed.")
        return
    query = state["query"]
    normalized = normalize_text(query)
    tokens = tokenize(query)
    no_stop = remove_stopwords(tokens) if engine.use_stopwords else tokens
    final = apply_stemming(no_stop) if engine.use_stemming else no_stop

    st.table(pd.DataFrame({
        "Step": ["Original query", "Normalized", "Tokenized", "After stopword removal", "Final tokens (stemmed)"],
        "Result": [query, normalized, ", ".join(tokens) or "-", ", ".join(no_stop) or "-", ", ".join(final) or "-"],
    }).set_index("Step"))

    c1, c2, c3 = st.columns(3)
    c1.metric("Matching candidates", f"{state['n_candidates']:,}")
    c2.metric("Search execution time", f"{state['elapsed'] * 1000:.2f} ms")
    c3.metric("Model", MODEL_NAMES[state["model"]])
    st.caption("Execution time covers the search call only, not the whole page response. "
               "Candidates are books matching at least one query term in the title or the description.")
    cfg = state["cfg"]
    st.caption(f"Title weight {cfg['title_weight']:.2f} / description weight {cfg['description_weight']:.2f}"
               + (f" / BM25 k1={cfg['k1']}, k2={cfg['k2']}, b={cfg['b']}" if state["model"] == "bm25" else ""))


def render_ranking_explanation(state: dict | None, index, engine) -> None:
    st.subheader("Ranking explanation")
    if not state or not state["results"]:
        st.info("Run a search with results to see the ranking explanation.")
        return
    tw, dw = state["cfg"]["title_weight"], state["cfg"]["description_weight"]
    rows = []
    for rank, r in enumerate(state["results"], start=1):
        rows.append({
            "Rank": rank, "Book ID": r["book_id"], "Title": display_title(r["title"], r["book_id"]),
            "Final score": round(r["score"], 4),
            "Title score": round(r["title_score"], 4), "Description score": round(r["description_score"], 4),
            f"Title x {tw:.2f}": round(tw * r["title_score"], 4),
            f"Description x {dw:.2f}": round(dw * r["description_score"], 4),
            "Exact title match": r["exact_title_match"],
            "Matched title terms": ", ".join(sorted(r["matched_title_terms"])),
            "Matched description terms": ", ".join(sorted(r["matched_description_terms"])),
        })
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    st.caption("Exact title matches are listed first, then books are ordered by final score. "
               "TF-IDF scores are cosine similarities; BM25 scores are relevance scores. Do not compare them.")

    with st.expander("Detailed term calculations"):
        _render_term_details(state, index, engine)


def _render_term_details(state: dict, index, engine) -> None:
    labels = {r["book_id"]: f"{r['book_id']} - {display_title(r['title'], r['book_id'])}" for r in state["results"]}
    book_id = st.selectbox("Book", list(labels), format_func=labels.get, key="detail_book")
    from src.preprocessing.text_processor import preprocess
    tokens = preprocess(state["query"], use_stopwords=engine.use_stopwords, use_stemming=engine.use_stemming)
    terms = list(dict.fromkeys(tokens))
    rows = []
    try:
        for field in ("title", "description"):
            avg = (index.title_average_document_length if field == "title"
                   else index.description_average_document_length)
            doc_len = index.get_document_length(book_id, field=field)
            for term in terms:
                tf = index.get_term_frequency(term, book_id, field=field)
                row = {"Field": field, "Term": term, "Term frequency": tf,
                       "Document frequency": index.get_document_frequency(term, field=field)}
                if state["model"] == "tfidf":
                    row["IDF"] = round(engine.tfidf.calculate_idf(term, field=field), 4)
                    row["TF-IDF weight"] = round(engine.tfidf.calculate_tfidf(term, book_id, field=field), 4)
                else:
                    row["IDF"] = round(engine.bm25.calculate_idf(term, field=field), 4)
                    row["Document TF factor"] = round(
                        engine.bm25.calculate_document_tf_factor(tf, doc_len, avg), 4)
                    row["Query TF factor"] = round(
                        engine.bm25.calculate_query_tf_factor(tokens.count(term)), 4)
                rows.append(row)
    except Exception as exc:    # a signature difference must not break the page
        st.warning("Detailed calculations are not available for this configuration.")
        with st.expander("Technical details"):
            st.exception(exc)
        return
    st.dataframe(pd.DataFrame(rows), hide_index=True)
