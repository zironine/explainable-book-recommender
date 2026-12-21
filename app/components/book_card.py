"""Result card shown for each retrieved book."""
from __future__ import annotations

import re

import streamlit as st

SHORT_DESCRIPTION_CHARS = 280
MODEL_NAMES = {"tfidf": "TF-IDF", "bm25": "BM25"}


def display_title(title: str, book_id: str) -> str:
    title = (title or "").strip()
    if not title:
        return f"Untitled book (ID {book_id})"
    # the dataset is lower-case: capitalise the start of each word ("wizard's" -> "Wizard's")
    return re.sub(r"(^|[\s(\[\"-])([a-z])", lambda m: m.group(1) + m.group(2).upper(), title)


def display_genre(genre: str) -> str:
    return ", ".join(g for g in (genre or "").split("|") if g) or "Unknown"


def short_description(text: str, limit: int = SHORT_DESCRIPTION_CHARS) -> tuple[str, bool]:
    text = (text or "").strip()
    if len(text) <= limit:
        return text, False
    cut = text[:limit].rsplit(" ", 1)[0].rstrip(",;:- ")
    return cut + "...", True


def matched_terms(result: dict) -> list[str]:
    return sorted(set(result.get("matched_title_terms", [])) | set(result.get("matched_description_terms", [])))


def why_text(result: dict) -> str:
    parts = []
    if result.get("exact_title_match"):
        parts.append("Its title exactly matches your search.")
    has_t = bool(result.get("matched_title_terms"))
    has_d = bool(result.get("matched_description_terms"))
    if has_t and has_d:
        parts.append("Words from your search appear in both its title and its description.")
    elif has_t:
        parts.append("Words from your search appear in its title.")
    elif has_d:
        parts.append("Words from your search appear in its description.")
    parts.append("The title and description each contributed to its ranking.")
    return " ".join(parts)


def open_book(book_id: str) -> None:
    st.session_state["selected_book"] = str(book_id)
    st.session_state["view"] = "details"


def render_book_card(result: dict, rank: int | None, key_prefix: str, model: str | None = None,
                     weights: tuple[float, float] | None = None) -> None:
    book_id = result["book_id"]
    with st.container(border=True, key=f"{key_prefix}_card_{book_id}"):
        heading = display_title(result.get("title", ""), book_id)
        st.markdown(f"#### {rank}. {heading}" if rank else f"#### {heading}")
        st.caption(f"Genre: {display_genre(result.get('genre', ''))}")

        short, truncated = short_description(result.get("description", ""))
        st.write(short if short else "_No description available._")
        if truncated:
            with st.expander("Read full description"):
                st.write(result["description"])

        terms = matched_terms(result)
        if terms:
            st.markdown("**Matched terms:** " + " ".join(f"`{t}`" for t in terms))

        score_label = f"{MODEL_NAMES.get(model or result.get('model', ''), 'Score')} score"
        st.caption(f"Rank {rank} · {score_label}: {result['score']:.4f}" if rank
                   else f"{score_label}: {result['score']:.4f}")

        with st.expander("Why this result appeared"):
            st.write(why_text(result))
            tw, dw = weights if weights else (None, None)
            rows = [f"- Title score: {result['title_score']:.4f}",
                    f"- Description score: {result['description_score']:.4f}"]
            if tw is not None:
                rows += [f"- Weighted title contribution: {tw * result['title_score']:.4f} (weight {tw:.2f})",
                         f"- Weighted description contribution: {dw * result['description_score']:.4f} (weight {dw:.2f})"]
            st.markdown("\n".join(rows))

        st.button("View details", key=f"{key_prefix}_view_{book_id}",
                  on_click=open_book, args=(book_id,))
