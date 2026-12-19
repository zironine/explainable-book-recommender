
from src.indexing.inverted_index import InvertedIndex
from src.preprocessing.text_processor import preprocess
from src.retrieval.bm25 import BM25


books = [
    {
        "book_id": "B1",
        "title": "Harry Potter",
        "description": "A young wizard discovers magiaverage_lec."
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

bm25 = BM25(index, k1=1.5, k2=100, b=0.75)

# Test query with two different terms.
query = "wizard magic"
query_tokens = preprocess(query)

print("--- Normal query ---")

for book_id in index.documents:
    score = bm25.calculate_score(
        query_tokens, book_id, field="description"
    )
    print(f"{book_id}: {score:.4f}")

# Test repeated query term.
repeated_query = "wizard wizard magic"
repeated_tokens = preprocess(repeated_query)

print("\n--- Query with repeated term ---")

for book_id in index.documents:
    score = bm25.calculate_score(
        repeated_tokens, book_id, field="description"
    )
    print(f"{book_id}: {score:.4f}")

# Test query frequency factor.
print("\n--- Query frequency factor ---")

print("qf=1:", bm25.calculate_query_tf_factor(1))
print("qf=2:", bm25.calculate_query_tf_factor(2))
print("qf=3:", bm25.calculate_query_tf_factor(3))
