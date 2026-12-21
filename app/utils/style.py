"""Small visual touches on top of the theme in .streamlit/config.toml.
Colours that must work in BOTH light and dark mode are fixed mid-tones; everything else
comes from the theme, so switching modes needs no code."""
from __future__ import annotations

import streamlit as st

_CSS = """
<style>
/* result cards: coffee accent on the left, soft corners */
[class*="_card_"] {
    border-left: 5px solid #A9714B !important;
    border-radius: 12px !important;
    box-shadow: 0 1px 4px rgba(60, 35, 20, 0.18);
}
/* header banner */
.bf-hero {
    background: linear-gradient(135deg, #3E2A1E 0%, #6F4426 60%, #8A5A36 100%);
    color: #F7EFE2;
    padding: 1.6rem 1.8rem;
    border-radius: 16px;
    margin-bottom: 1.2rem;
    box-shadow: 0 2px 8px rgba(40, 22, 12, 0.35);
}
.bf-hero h1 { margin: 0; padding: 0; color: #F7EFE2; font-size: 2.3rem; line-height: 1.2; }
.bf-hero p  { margin: 0.35rem 0 0 0; color: #E8D5B7; font-size: 1.05rem; }
/* tabs and form: a little breathing room */
[data-testid="stForm"] { border-radius: 14px; }
</style>
"""


def inject_css() -> None:
    st.markdown(_CSS, unsafe_allow_html=True)


def render_hero(title: str, tagline: str) -> None:
    st.markdown(f'<div class="bf-hero"><h1>{title}</h1><p>{tagline}</p></div>', unsafe_allow_html=True)
