"""
Check what the cleaner removed as duplicates.

The cleaner removes a record only if title AND description are both identical to an
earlier record. This script re-reads the raw files and verifies that, comparing every
dropped record with the one kept (the first), and also reports how many KEPT records
share a description with a different title (different books, not removed).

Run from the project root:
    python tests/check_duplicates.py
    python tests/check_duplicates.py --texts data/raw/books/texts.txt --scores data/raw/books/score.txt

Writes a report to data/duplicate_report.txt and prints only a short summary.
"""
import argparse
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.data.cleaner import CLASS_TO_GENRE, clean_text, read_lines, split_title  # noqa: E402

SHORT_WORDS = 10      # descriptions shorter than this may be generic placeholders
MAX_EXAMPLES = 15


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--texts", default="data/raw/books/texts.txt")
    ap.add_argument("--scores", default="data/raw/books/score.txt")
    ap.add_argument("--report", default="data/duplicate_report.txt")
    a = ap.parse_args()

    texts, scores = read_lines(a.texts), read_lines(a.scores)
    assert len(texts) == len(scores), "texts/scores line counts differ"

    groups = defaultdict(list)   # (title, description) -> records in file order
    by_desc = Counter()          # description -> number of records
    for i, (t, s) in enumerate(zip(texts, scores), start=1):
        raw = clean_text(t)
        title, desc = split_title(raw)
        code = s.strip()
        if desc == "" or code not in CLASS_TO_GENRE:
            continue   # these were removed for other reasons, not as duplicates
        by_desc[desc] += 1
        groups[(title, desc)].append(
            {"row": i, "raw": raw, "title": title, "desc": desc, "code": code})

    cats = Counter()
    examples = defaultdict(list)
    group_sizes = Counter()
    short_dups = 0
    for key, recs in groups.items():
        if len(recs) < 2:
            continue
        group_sizes[len(recs)] += 1
        kept = recs[0]
        for d in recs[1:]:
            if d["code"] == kept["code"]:
                cat = "A. complete copy (same title, description, genre)"
            else:
                cat = "B. same title and description, DIFFERENT genre (genres merged)"
            cats[cat] += 1
            if len(d["desc"].split()) < SHORT_WORDS:
                short_dups += 1
            if len(examples[cat]) < MAX_EXAMPLES:
                examples[cat].append((kept, d))

    total = sum(cats.values())
    lines = [f"Removed duplicate records analysed: {total}",
             f"Duplicate groups: {sum(group_sizes.values())}  (group size -> count: {dict(sorted(group_sizes.items()))})",
             f"Removed duplicates with a description under {SHORT_WORDS} words: {short_dups}",
             f"Kept records that share a description with a different title: "
             f"{sum(c for c in by_desc.values() if c > 1)} (not removed)", ""]
    for cat in sorted(cats):
        pct = 100 * cats[cat] / total if total else 0
        lines.append(f"{cat}: {cats[cat]} ({pct:.1f}%)")
    lines.append("")
    for cat in sorted(examples):
        lines.append(f"##### Examples for {cat}")
        for kept, d in examples[cat]:
            lines.append(f"  kept row {kept['row']} (class {kept['code']}) title: {kept['title'][:80]!r}")
            lines.append(f"  dropped row {d['row']} (class {d['code']}) title: {d['title'][:80]!r}")
            lines.append(f"    description: {d['desc'][:150]!r}")
            lines.append("")
    Path(a.report).parent.mkdir(parents=True, exist_ok=True)
    Path(a.report).write_text("\n".join(lines), encoding="utf-8")

    print(f"{total} removed duplicates analysed")
    for cat in sorted(cats):
        print(f"  {cat}: {cats[cat]}")
    print(f"Full report: {a.report}")


if __name__ == "__main__":
    main()