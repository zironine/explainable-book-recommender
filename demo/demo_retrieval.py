
from src.indexing.inverted_index import InvertedIndex
from src.retrieval.search_engine import SearchEngine

books = [
    {
        "book_id": "B1",
        "title": "Harry Potter",
        "description": "A young wizard discovers magic."
    },
    {
        "book_id": "B2",
        "title": "The Hobbit",
        "description": "A wizard helps a hobbit fight a dragon."
    },
    {
        "book_id": "B3",
        "title": "The Silent Patient",
        "description": "A detective investigates a mysterious crime."
    }
]

index = InvertedIndex()
index.build_index(books)

queries = [
    "wizard magic",
    "Harry Potter",
    "dragon",
    "spaceship galaxy"
]

for model in ["tfidf", "bm25"]:
    engine = SearchEngine(index, model=model)

    print("RETRIEVAL MODEL:", model.upper())

    for query in queries:
        print(f"\nQuery: {query}")

        results = engine.search(query, top_k=3)

        if not results:
            print("No matching books.")
            continue

        for rank, result in enumerate(results, start=1):
            print(f"\nRank {rank}: {result['title']}")
            print(f"Score: {result['score']:.4f}")
            print(f"Title contribution: {result['title_score']:.4f}")
            print(
                f"Description contribution: "
                f"{result['description_score']:.4f}"
            )
            print(
                "Matched title terms:",
                result["matched_title_terms"]
            )
            print(
                "Matched description terms:",
                result["matched_description_terms"]
            )
