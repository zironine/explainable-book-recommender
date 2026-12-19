
from src.indexing.inverted_index import InvertedIndex
from src.preprocessing.text_processor import preprocess
from src.retrieval.tfidf import TFIDF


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

model = TFIDF(index)

print("IDF wizard:", model.calculate_idf("wizard"))
print("IDF magic:", model.calculate_idf("magic"))

print(
    "TF-IDF wizard in B1:",
    model.calculate_tfidf("wizard", "B1")
)

query_tokens = preprocess("wizard magic")

query_vector = model.build_query_vector(
    query_tokens, field="description"
)

print("Query vector:", query_vector)
