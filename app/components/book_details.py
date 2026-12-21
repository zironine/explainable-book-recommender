"""Full details for one book, plus the 'similar books' section."""
from __future__ import annotations

import streamlit as st

from components.book_card import MODEL_NAMES, display_genre, display_title, render_book_card


def back_to_results() -> None:
    st.session_state["view"] = "search"


def request_similar(book_id: str) -> None:
    st.session_state["similar_for"] = str(book_id)


def render_book_details(book: dict, result: dict | None, search_state: dict | None) -> None:
    book_id = str(book["book_id"])
    st.button("< Back to results", key="back_to_results", on_click=back_to_results)

    st.header(display_title(book.get("title", ""), book_id))
    c1, c2 = st.columns(2)
    c1.markdown(f"**Genre:** {display_genre(book.get('genre', ''))}")
    c2.markdown(f"**Book ID:** {book_id}")

    st.subheader("Description")
    st.write(book.get("description") or "_No description available._")

    st.subheader("Why it matched")
    if result is None or search_state is None:
        st.caption("This book is not part of the current search results, so there is no ranking information for it.")
        return

    cfg = search_state["cfg"]
    tw, dw = cfg["title_weight"], cfg["description_weight"]
    st.markdown(f"**Retrieval model:** {MODEL_NAMES[search_state['model']]}")
    m1, m2, m3 = st.columns(3)
    m1.metric("Ranking score", f"{result['score']:.4f}")
    m2.metric(f"Title score (x {tw:.2f})", f"{result['title_score']:.4f}")
    m3.metric(f"Description score (x {dw:.2f})", f"{result['description_score']:.4f}")
    st.caption("Scores are only meaningful for comparing books within the same search. "
               "They are not percentages and TF-IDF and BM25 scores cannot be compared with each other.")
    t_terms = result.get("matched_title_terms", [])
    d_terms = result.get("matched_description_terms", [])
    st.markdown("**Matched terms in the title:** " + (" ".join(f"`{t}`" for t in sorted(t_terms)) or "none"))
    st.markdown("**Matched terms in the description:** " + (" ".join(f"`{t}`" for t in sorted(d_terms)) or "none"))
    if result.get("exact_title_match"):
        st.success("The title exactly matches your search.")


def render_similar_section(similar: list[dict], model: str, weights: tuple[float, float]) -> None:
    st.subheader("Books with Similar Content")
    st.caption("Based only on how similar the descriptions are. No ratings, reading histories or personal "
               "profiles are used, so these are not personal recommendations.")
    if not similar:
        st.info("No books with similar content were found.")
        return
    for rank, result in enumerate(similar, start=1):
        render_book_card(result, rank, key_prefix="sim", model=model, weights=weights)
