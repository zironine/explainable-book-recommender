
from pathlib import Path

import pandas as pd

from src.data.loader import load_books
from src.indexing.inverted_index import InvertedIndex
from src.retrieval.search_engine import SearchEngine
from src.evaluation.queries import QUERIES


DATA_PATH = Path("data/processed/books.csv")
OUTPUT_PATH = Path("data/evaluation/judgments_template.csv")


def main():

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}\n"
            "Make sure the dataset branch is available locally."
        )

    books_df = load_books(DATA_PATH)
    books = books_df.to_dict(orient="records")

    print(f"Loaded {len(books)} books.")

    index = InvertedIndex()
    index.build_index(books)

    tfidf_engine = SearchEngine(index, model="tfidf")
    bm25_engine = SearchEngine(index, model="bm25")

    rows = []

    for query_number, query in enumerate(QUERIES, start=1):

        print(f"Preparing query {query_number}/{len(QUERIES)}: {query}")

        tfidf_results = tfidf_engine.search(query, top_k=10)
        bm25_results = bm25_engine.search(query, top_k=10)

        # Store each unique book only once for this query.
        pooled_books = {}

        for rank, result in enumerate(tfidf_results, start=1):
            book_id = result["book_id"]

            pooled_books[book_id] = {
                "query": query,
                "book_id": book_id,
                "title": result["title"],
                "description": result["description"],
                "tfidf_rank": rank,
                "bm25_rank": "",
                "relevance_grade": ""
            }

        for rank, result in enumerate(bm25_results, start=1):
            book_id = result["book_id"]

            if book_id not in pooled_books:
                pooled_books[book_id] = {
                    "query": query,
                    "book_id": book_id,
                    "title": result["title"],
                    "description": result["description"],
                    "tfidf_rank": "",
                    "bm25_rank": rank,
                    "relevance_grade": ""
                }
            else:
                pooled_books[book_id]["bm25_rank"] = rank

        rows.extend(pooled_books.values())

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame(rows)

    df.to_csv(OUTPUT_PATH, index=False, encoding="utf-8")

    print(f"\nJudgment template created: {OUTPUT_PATH}")
    print(f"Total query-book pairs: {len(df)}")
    print("\nFill relevance_grade with a value from 0 to 4.")


if __name__ == "__main__":
    main()
