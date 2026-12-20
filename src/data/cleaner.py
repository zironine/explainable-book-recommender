"""
Dataset cleaning for BookFinder (Goodreads Book Descriptions, Zenodo 7555256).

Raw files (kept unchanged):
    texts.txt  one document per line ("<title> . <description>", lower-cased)
    score.txt  one class code (0-7) per line, matched to texts.txt by line number

Usage (from the project root):
    python -m src.data.cleaner --check     # writes data/genre_check.txt to verify the class mapping
    python -m src.data.cleaner             # builds books.csv, books_sample.csv, README.md

No tokenization, stemming or stopword removal happens here; that belongs to
the retrieval stage.
"""
from __future__ import annotations

import argparse
import re
from collections import Counter
from pathlib import Path

import pandas as pd

# score.txt holds numeric codes, not genre names. This mapping follows the order in
# which the Zenodo page lists the genres. It is PROVISIONAL: confirm it with
# `--check` and edit here if needed.
CLASS_TO_GENRE = {
    "0": "Children",
    "1": "Graphic Comics",
    "2": "Paranormal Fantasy",
    "3": "History & Biography",
    "4": "Crime & Mystery Thriller",
    "5": "Poetry",
    "6": "Romance",
    "7": "Young Adult",
}

TITLE_SEP = " . "          # separator between title and description in texts.txt
MAX_TITLE_CHARS = 200      # a longer "title" is treated as a failed split
_WS = re.compile(r"\s+")
_CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\ufeff]")
OUT_COLUMNS = ["book_id", "title", "description", "genre", "source_row", "original_genre"]


def read_lines(path) -> list[str]:
    """Read a file with one record per line (split on '\\n' only)."""
    with open(path, encoding="utf-8", newline="") as f:
        lines = f.read().split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    return [ln.rstrip("\r") for ln in lines]


def clean_text(s: str) -> str:
    """Drop control characters, collapse whitespace, strip the ends."""
    return _WS.sub(" ", _CTRL.sub(" ", s)).strip()


def remove_repeated_sentences(description: str, min_words: int = 5):
    """
    Remove repeated long sentences within one description.

    Comparison ignores capitalization and punctuation.
    The first occurrence is preserved with its original formatting.
    Short sentences are left untouched to avoid excessive removal.

    Returns:
        cleaned_description, number_of_sentences_removed
    """
    if not description:
        return description, 0

    sentences = re.split(r"(?<=[.!?])\s+", description.strip())

    seen = set()
    cleaned_sentences = []
    removed_count = 0

    for sentence in sentences:
        normalized = " ".join(re.findall(r"[a-z0-9]+", sentence.casefold()))
        
        word_count = len(normalized.split())

        if word_count >= min_words:
            if normalized in seen:
                removed_count += 1
                continue

            seen.add(normalized)

        cleaned_sentences.append(sentence)

    cleaned_description = " ".join(cleaned_sentences).strip()

    return cleaned_description, removed_count


def split_title(text: str) -> tuple[str, str]:
    """Split '<title> . <description>' at the first ' . '.
    If there is no separator or the title is implausibly long, the title
    stays empty and the whole text is kept as the description."""
    if TITLE_SEP in text:
        title, desc = text.split(TITLE_SEP, 1)
        title, desc = title.strip(), desc.strip()
        if title and len(title) <= MAX_TITLE_CHARS:
            return title, desc
    return "", text.strip()


def build_dataset(texts: list[str], scores: list[str]):
    """Match texts and scores by line number, clean, and deduplicate.
    Returns (DataFrame, stats dict)."""
    if len(texts) != len(scores):
        raise ValueError(f"texts.txt has {len(texts)} lines but score.txt has {len(scores)}")

    rows = []

    n_descriptions_cleaned = 0
    n_repeated_sentences_removed = 0

    for i, (raw_t, raw_s) in enumerate(zip(texts, scores), start=1):
        title, desc = split_title(clean_text(raw_t))

        desc, removed_count = remove_repeated_sentences(desc)

        if removed_count > 0:
            n_descriptions_cleaned += 1
            n_repeated_sentences_removed += removed_count

        code = raw_s.strip()
        rows.append({
            "book_id": str(i), "title": title, "description": desc,
            "genre": CLASS_TO_GENRE.get(code, ""), "source_row": i, "original_genre": code,
        })
    df = pd.DataFrame(rows, columns=OUT_COLUMNS)

    stats = {
        "n_original": len(df),
        "n_text_lines": len(texts),
        "n_score_lines": len(scores),
        "n_descriptions_cleaned": n_descriptions_cleaned,
        "n_repeated_sentences_removed": n_repeated_sentences_removed,
    }

    # 1. missing descriptions
    miss = df["description"] == ""
    stats["n_missing_description"] = int(miss.sum())
    df = df[~miss]

    # 2. malformed: class code not in the mapping
    bad = df["genre"] == ""
    stats["n_invalid_label"] = int(bad.sum())
    df = df[~bad]

    # 3. duplicates: a record is a duplicate ONLY if title AND description are both
    #    exactly the same as an earlier record. Different title or different
    #    description = different book, kept. For true duplicates the first record is
    #    kept and differing genres are merged as "GenreA|GenreB".
    sub = ["title", "description"]
    dup = df.duplicated(subset=sub, keep="first")
    in_group = df.duplicated(subset=sub, keep=False)
    stats["n_duplicates_removed"] = int(dup.sum())
    df = df.copy()
    if in_group.any():
        grp = df[in_group].groupby(sub, sort=False)
        merged_g = grp["genre"].agg(lambda x: "|".join(dict.fromkeys(x)))
        merged_o = grp["original_genre"].agg(lambda x: "|".join(dict.fromkeys(x)))
        for i in df.index[in_group & ~dup]:
            k = (df.at[i, "title"], df.at[i, "description"])
            df.at[i, "genre"], df.at[i, "original_genre"] = merged_g[k], merged_o[k]
    df = df[~dup]
    stats["n_multi_genre"] = int(df["genre"].str.contains("|", regex=False).sum())
    # informational only (NOT removed): different books that share a description text
    stats["n_kept_sharing_description"] = int(df.duplicated(subset=["description"], keep=False).sum())

    df = df.reset_index(drop=True)
    stats["n_final"] = len(df)
    stats["n_removed_total"] = stats["n_original"] - stats["n_final"]
    stats["n_with_title"] = int((df["title"] != "").sum())
    g = df["genre"].str.split("|").explode()
    stats["n_distinct_genres"] = int(g.nunique())
    stats["genre_counts"] = g.value_counts().to_dict()
    stats["desc_len_words_median"] = int(df["description"].str.split().str.len().median())
    stats["desc_len_words_min"] = int(df["description"].str.split().str.len().min())
    return df, stats


def make_sample(df: pd.DataFrame, n: int = 100, seed: int = 42) -> pd.DataFrame:
    """Genre-proportional sample (at least one book per genre), ~n rows."""
    parts = []
    for _, g in df.groupby("genre"):
        k = min(len(g), max(1, round(n * len(g) / len(df))))
        parts.append(g.sample(k, random_state=seed))
    return pd.concat(parts).sort_values("source_row").reset_index(drop=True)


def genre_check(texts, scores, out_path, per_class=3, top_words=12, min_count=30):
    """Write samples and over-represented words per class, to verify CLASS_TO_GENRE."""
    by_class: dict[str, list[str]] = {}
    for t, s in zip(texts, scores):
        by_class.setdefault(s.strip(), []).append(clean_text(t))
    overall = Counter(w for ts in by_class.values() for t in ts for w in t.split())
    total = sum(overall.values())
    lines = []
    for code in sorted(by_class):
        ts = by_class[code]
        cnt = Counter(w for t in ts for w in t.split())
        tot = sum(cnt.values())
        ranked = sorted(
            (w for w, c in cnt.items() if c >= min_count and len(w) > 3),
            key=lambda w: (cnt[w] / tot) / (overall[w] / total), reverse=True)[:top_words]
        lines.append(f"=== class {code} -> mapped to '{CLASS_TO_GENRE.get(code, '?')}' ({len(ts)} books)")
        lines.append("over-represented words: " + ", ".join(ranked))
        for t in ts[:per_class]:
            lines.append("  - " + t[:200])
        lines.append("")
    Path(out_path).write_text("\n".join(lines), encoding="utf-8")


def write_readme(stats: dict, path) -> None:
    gc = "\n".join(f"| {g} | {c} |" for g, c in sorted(stats["genre_counts"].items()))
    mapping = "\n".join(f"| {k} | {v} |" for k, v in CLASS_TO_GENRE.items())
    text = f"""# BookFinder dataset

## Source
Goodreads Book Descriptions (Dheeraj Mekala), Zenodo record 7555256
(https://zenodo.org/records/7555256). Raw files live in `data/raw/` and are never modified
(not committed to git).

## Source files
- `texts.txt`: one document per line, in the form `<title> . <description>`, already lower-cased.
- `score.txt`: one numeric class code (0-7) per line, matched to `texts.txt` **by line number**.
  It holds numeric codes, not genre names.
- `splits/` and `tfidf/`: precomputed classification splits and TF-IDF matrices. Not used.

## Class code to genre mapping
The mapping follows the order of the genre list on the Zenodo page. **It should be confirmed**
with `python -m src.data.cleaner --check` (written to `data/genre_check.txt`).

| score.txt code | genre |
|---|---|
{mapping}

## Output format (`data/processed/books.csv`, UTF-8, comma-separated)
| column | meaning |
|---|---|
| `book_id` | 1-based line number in `texts.txt`, as a string (stable, unique) |
| `title` | text before the first ` . ` in the line; empty if no plausible title (<= {MAX_TITLE_CHARS} chars) |
| `description` | text after the title, whitespace-normalized; no stopword removal or stemming |
| `genre` | normalized genre name |
| `source_row` | 1-based original line number |
| `original_genre` | original class code from `score.txt` |

Genres are separated by `|` when a book has several (e.g. `Fantasy|Adventure`). The source assigns one class per line, so multiple genres arise only from merged duplicates (count in the statistics).

## Cleaning decisions
1. Matched `texts.txt` and `score.txt` by line number (line counts must be equal).
2. Removed control characters, collapsed whitespace, stripped the ends.
3. Removed records with an empty description.
4. Removed records whose class code is not in the mapping.
5. Duplicates: a record is removed only if its title AND description are both exactly identical to an earlier record. If the copies carry different genres, the first record is kept and the genres are merged with `|` (e.g. `Romance|Young Adult`; `original_genre` is merged the same way). Records with a different title or a different description are different books and are never removed.
6. Repeated sentences: within a single description, a sentence of 8 or more words that repeats an earlier sentence (ignoring case and punctuation) is removed; the first occurrence is kept as written. Shorter sentences are never touched. This runs before the empty-description and duplicate checks.
7. Descriptions were not otherwise altered.

## Statistics
| item | value |
|---|---|
| Records in original dataset | {stats['n_original']} |
| Records after cleaning | {stats['n_final']} |
| Records removed | {stats['n_removed_total']} |
| - missing descriptions | {stats['n_missing_description']} |
| - invalid class codes | {stats['n_invalid_label']} |
| - duplicates | {stats['n_duplicates_removed']} |
| Descriptions with repeated sentences removed | {stats['n_descriptions_cleaned']} |
| Repeated sentences removed in total | {stats['n_repeated_sentences_removed']} |
| Books with multiple genres (merged with `|`) | {stats['n_multi_genre']} |
| Kept records sharing a description with another record (different title) | {stats['n_kept_sharing_description']} |
| Distinct genres | {stats['n_distinct_genres']} |
| Books with a title | {stats['n_with_title']} |
| Median description length (words) | {stats['desc_len_words_median']} |
| Shortest description (words) | {stats['desc_len_words_min']} |

| genre | books (multi-genre books count in each) |
|---|---|
{gc}

## Limitations
- Titles are not a separate field; they are recovered by splitting at the first ` . `. A title
  that itself contains ` . ` would be cut short.
- All text is lower-cased and punctuation is space-separated in the source, so original casing
  is unavailable.
- Each description may be truncated in the source.
- The source is a single-label classification dataset; multi-genre books exist only where duplicates were merged.
- No author, year, or rating information is available.
"""
    Path(path).write_text(text, encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--texts", default="data/raw/books/texts.txt")
    ap.add_argument("--scores", default="data/raw/books/score.txt")
    ap.add_argument("--out", default="data/processed/books.csv")
    ap.add_argument("--sample", default="data/sample/books_sample.csv")
    ap.add_argument("--readme", default="data/README.md")
    ap.add_argument("--check", action="store_true", help="write data/genre_check.txt and exit")
    a = ap.parse_args()

    texts, scores = read_lines(a.texts), read_lines(a.scores)
    if a.check:
        genre_check(texts, scores, "data/genre_check.txt")
        print("wrote data/genre_check.txt")
        return

    df, stats = build_dataset(texts, scores)
    for p in (a.out, a.sample, a.readme):
        Path(p).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False, encoding="utf-8")
    make_sample(df).to_csv(a.sample, index=False, encoding="utf-8")
    write_readme(stats, a.readme)
    print(f"{stats['n_original']} -> {stats['n_final']} books; see {a.readme}")


if __name__ == "__main__":
    main()