
from src.indexing.inverted_index import InvertedIndex
from src.retrieval.search_engine import SearchEngine


books = [
    {
        "book_id": "B1",
        "title": "Harry Potter",
        "description": "A young wizard discovers magic.",
        "genre": "Fantasy"
    },
    {
        "book_id": "B2",
        "title": "The Hobbit",
        "description": "A wizard helps a hobbit fight a dragon.",
        "genre": "Fantasy"
    },
    {
        "book_id": "B3",
        "title": "The Silent Patient",
        "description": "A detective investigates a mysterious crime.",
        "genre": "Mystery"
    }
]

index = InvertedIndex()
index.build_index(books)

for model in ("tfidf", "bm25"):
    print(f"\n========== {model.upper()} ==========")

    engine = SearchEngine(index, model=model)

    print("\nQuery: wizard magic")

    results = engine.search("wizard magic", top_k=3)

    for result in results:
        print(
            result["book_id"],
            result["title"],
            f"Score: {result['score']:.4f}"
        )
        print("Title matches:", result["matched_title_terms"])
        print("Description matches:",
              result["matched_description_terms"])

    # B1 should rank above B2 for this query.
    assert results[0]["book_id"] == "B1"
    assert {r["book_id"] for r in results} == {"B1", "B2"}

    print("\nQuery: The Hobbit")

    results = engine.search("The Hobbit", top_k=3)

    assert results[0]["book_id"] == "B2"
    assert results[0]["exact_title_match"] is True

    print("First result:", results[0]["title"])

    # No matching terms.
    assert engine.search("spaceship galaxy") == []

    print("No-match test passed.")

print("\nAll search engine tests passed!")
