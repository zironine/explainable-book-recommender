
from src.indexing.inverted_index import InvertedIndex


books = [
    {
        "book_id": "B1",
        "title": "The Young Wizard",
        "description": "A young wizard discovers magic magic.",
        "genre": "Fantasy"
    },
    {
        "book_id": "B2",
        "title": "The Dragon",
        "description": "A wizard fights a dragon.",
        "genre": "Fantasy"
    },
    {
        "book_id": "B3",
        "title": "The Mystery",
        "description": "A detective discovers a mystery.",
        "genre": "Mystery"
    }
]


# Build the index
index = InvertedIndex()
index.build_index(books)


print("Number of documents:", index.document_count)
print("Vocabulary size:", len(index.get_vocabulary()))
print("Average document length:", index.average_document_length)


print("\nInverted Index:")

for term, postings in index.index.items():
    print(term, "->", postings)


print("\nDocument Frequency:")
for term, frequency in index.document_frequency.items():
    print(term, "->", frequency)


print("\nTerm Frequency:")
print("wizard in B1:", index.get_term_frequency("wizard", "B1"))
print("magic in B1:", index.get_term_frequency("magic", "B1"))


print("\nPostings for wizard:")
print(index.get_postings("wizard"))


print("\nSearch for 'wizard magic':")
print(index.search_documents("wizard magic"))
