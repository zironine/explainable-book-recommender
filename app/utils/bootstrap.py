"""Start-up helpers that must run BEFORE any `src` module is imported."""
from __future__ import annotations

import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent.parent
ROOT = APP_DIR.parent


def setup_paths() -> None:
    """Make `src` (project root) and `components` / `utils` (app folder) importable."""
    for p in (str(ROOT), str(APP_DIR)):
        if p not in sys.path:
            sys.path.insert(0, p)


def ensure_nltk_data() -> None:
    """src/preprocessing/text_processor.py loads the NLTK stopword list when it is
    imported and crashes if the corpus is missing, so make sure it is present first."""
    import nltk

    try:
        nltk.data.find("corpora/stopwords")
    except LookupError:
        if not nltk.download("stopwords", quiet=True):
            raise RuntimeError(
                "The NLTK stopwords list is missing and could not be downloaded. "
                "Run: python -m nltk.downloader stopwords"
            )
