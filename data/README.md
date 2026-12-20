# BookFinder dataset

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
| 0 | Children |
| 1 | Graphic Comics |
| 2 | Paranormal Fantasy |
| 3 | History & Biography |
| 4 | Crime & Mystery Thriller |
| 5 | Poetry |
| 6 | Romance |
| 7 | Young Adult |

## Output format (`data/processed/books.csv`, UTF-8, comma-separated)
| column | meaning |
|---|---|
| `book_id` | 1-based line number in `texts.txt`, as a string (stable, unique) |
| `title` | text before the first ` . ` in the line; empty if no plausible title (<= 200 chars) |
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
| Records in original dataset | 33594 |
| Records after cleaning | 33580 |
| Records removed | 14 |
| - missing descriptions | 0 |
| - invalid class codes | 0 |
| - duplicates | 14 |
| Descriptions with repeated sentences removed | 33037 |
| Repeated sentences removed in total | 213897 |
| Books with multiple genres (merged with `|`) | 0 |
| Kept records sharing a description with another record (different title) | 1802 |
| Distinct genres | 8 |
| Books with a title | 33579 |
| Median description length (words) | 126 |
| Shortest description (words) | 2 |

| genre | books (multi-genre books count in each) |
|---|---|
| Children | 4685 |
| Crime & Mystery Thriller | 4885 |
| Graphic Comics | 4934 |
| History & Biography | 4562 |
| Paranormal Fantasy | 4349 |
| Poetry | 1226 |
| Romance | 4440 |
| Young Adult | 4499 |

## Limitations
- Titles are not a separate field; they are recovered by splitting at the first ` . `. A title
  that itself contains ` . ` would be cut short.
- All text is lower-cased and punctuation is space-separated in the source, so original casing
  is unavailable.
- Each description may be truncated in the source.
- The source is a single-label classification dataset; multi-genre books exist only where duplicates were merged.
- No author, year, or rating information is available.
