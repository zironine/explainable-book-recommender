# BookFinder Streamlit app

Run from the **project root** (the folder that contains `src/`, `data/` and `app/`):

```bash
pip install streamlit pandas nltk
streamlit run app/app.py
```

- Reads `data/processed/books.csv`. If it is missing, the app falls back to `data/sample/books_sample.csv`
  and shows a warning. Set the environment variable `BOOKFINDER_DATA` to use another CSV.
- The NLTK stopword list is downloaded automatically on first start if it is missing
  (`src/preprocessing/text_processor.py` needs it at import time and is not modified).
- The index is built once (`st.cache_resource`) and reused. Changing field weights or BM25 settings only
  creates new `SearchEngine` objects; the index is never rebuilt.
- Nothing in `src/` is modified and no IR algorithm is re-implemented here.

## Theme
Colours live in `.streamlit/config.toml` at the project root (parchment/coffee light theme, dark-roast/caramel dark theme;
needs Streamlit >= 1.51). The app follows the system setting; switch with the top-right menu (⋮) > Settings > Theme.
Run the app from the project root so Streamlit finds `.streamlit/`.

Tests (headless, no browser): `python tests/test_app_ui.py`

## Layout
```
app/
  app.py                       page flow, session state, expert-mode tabs
  components/
    search_interface.py        search form, search execution, result list, genre filter
    book_card.py               result card
    book_details.py            details page + "Books with Similar Content"
    expert_panel.py            sidebar settings, query analysis, ranking explanation
    statistics.py              dataset + index statistics, term inspector
  utils/
    bootstrap.py               sys.path + NLTK data (runs before any src import)
    load_system.py             cached dataset/index/engine creation
    style.py                   header banner and card styling (works in light and dark)
    recommendations.py         similar books (reuses SearchEngine.search)
```
