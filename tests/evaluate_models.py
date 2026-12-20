
from pathlib import Path

import pandas as pd

from src.data.loader import load_books
from src.indexing.inverted_index import InvertedIndex
from src.retrieval.search_engine import SearchEngine
from src.evaluation.queries import QUERIES
from src.evaluation.metrics import evaluate_search_engine


DATA_PATH = Path("data/processed/books.csv")
JUDGMENTS_PATH = Path("data/evaluation/judgments_template.csv")


def load_judgments(path):

    df = pd.read_csv(path, keep_default_na=False)
    df["book_id"] = df["book_id"].astype(str).str.strip()

    if "relevance_grade" not in df.columns:
        raise ValueError("Missing relevance_grade column.")

    if (df["relevance_grade"] == "").any():
        raise ValueError(
            "Some books have not been judged. "
            "Fill in every relevance_grade first."
        )

    df["relevance_grade"] = pd.to_numeric(
        df["relevance_grade"],
        errors="raise"
    )

    if not df["relevance_grade"].between(0, 4).all():
        raise ValueError("Grades must be between 0 and 4.")

    if not (df["relevance_grade"] % 1 == 0).all():
        raise ValueError("Grades must be integers.")

    binary_judgments = {}
    graded_judgments = {}

    for query, group in df.groupby("query"):

        graded = {
            row["book_id"]: int(row["relevance_grade"])
            for _, row in group.iterrows()
        }

        graded_judgments[query] = graded

        binary_judgments[query] = {
            book_id
            for book_id, grade in graded.items()
            if grade > 0
        }

    return binary_judgments, graded_judgments


def main():

    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    if not JUDGMENTS_PATH.exists():
        raise FileNotFoundError(
            "Judgment file not found. Run prepare_evaluation.py first."
        )

    books_df = load_books(DATA_PATH)
    books = books_df.to_dict(orient="records")

    print(f"Loaded {len(books)} books.")

    index = InvertedIndex()
    index.build_index(books)

    binary_judgments, graded_judgments = load_judgments(
        JUDGMENTS_PATH
    )

    # Only evaluate queries that have judgments.
    queries = [
        query for query in QUERIES
        if query in binary_judgments
    ]

    if not queries:
        raise ValueError("No evaluation queries have judgments.")

    tfidf_engine = SearchEngine(index, model="tfidf")
    bm25_engine = SearchEngine(index, model="bm25")

    tfidf_results = evaluate_search_engine(
        tfidf_engine,
        queries,
        binary_judgments,
        graded_judgments,
        k=5,
        map_depth=10
    )

    bm25_results = evaluate_search_engine(
        bm25_engine,
        queries,
        binary_judgments,
        graded_judgments,
        k=5,
        map_depth=10
    )

    comparison = pd.DataFrame(
        [tfidf_results, bm25_results],
        index=["TF-IDF", "BM25"]
    )

    print("\nEvaluation results")
    print(comparison.round(4).to_string())

    output_path = Path("data/evaluation/model_comparison.csv")
    comparison.to_csv(output_path)

    print(f"\nSaved results to: {output_path}")


if __name__ == "__main__":
    main()
