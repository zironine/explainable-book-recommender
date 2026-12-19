
from src.indexing.inverted_index import InvertedIndex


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

print("Number of documents:", index.document_count)

print("\nTitle vocabulary:")
print(index.get_vocabulary("title"))

print("\nDescription vocabulary:")
print(index.get_vocabulary("description"))

print("\nTitle postings for 'harri':")
print(index.get_postings("harri", "title"))

print("\nDescription postings for 'wizard':")
print(index.get_postings("wizard", "description"))

print("\nTitle average length:")
print(index.title_average_document_length)

print("\nDescription average length:")
print(index.description_average_document_length)

print("\nSearch 'Harry Potter' in title:")
print(index.search_documents("Harry Potter", field="title"))

print("\nSearch 'dragon' in description:")
print(index.search_documents("dragon", field="description"))

print("\nSearch 'wizard' in both fields:")
print(index.search_documents("wizard"))
