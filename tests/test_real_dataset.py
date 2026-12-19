
from src.data.loader import load_books
from src.indexing.inverted_index import InvertedIndex

# Load the processed dataset
books_df = load_books("data/processed/books.csv")

print("Dataset shape:", books_df.shape)
print("Columns:", books_df.columns.tolist())

# Convert DataFrame into the format expected by InvertedIndex
books = books_df.to_dict(orient="records")

# Build the index
index = InvertedIndex()
index.build_index(books)

print("\nIndex statistics:")
print("Number of documents:", index.document_count)
print("Vocabulary size:", len(index.get_vocabulary()))
print("Average document length:", index.average_document_length)

# Test a real query
query = "magic adventure fantasy"

results = index.search_documents(query)

print("\nQuery:", query)
print("Matching documents:", len(results))
print("First 10 matching IDs:", list(results)[:10])
