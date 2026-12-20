
from src.indexing.inverted_index import InvertedIndex


def main():

    # Small example corpus
    books = [
        {
            "book_id": "B1",
            "title": "Harry Potter",
            "description": "A young wizard discovers magic"
        },
        {
            "book_id": "B2",
            "title": "The Hobbit",
            "description": "A young hobbit fights a dragon"
        },
        {
            "book_id": "B3",
            "title": "The Silent Patient",
            "description": "A psychologist investigates a mystery"
        }
    ]

    # Build the inverted index
    index = InvertedIndex()
    index.build_index(books)

    print("INVERTED INDEX DEMONSTRATION")

    print("\nTotal documents:", index.document_count)



    print("\n1. TITLE INVERTED INDEX")

    print("\nTitle vocabulary:")
    print(sorted(index.get_vocabulary(field="title")))

    print("\nTitle postings:")

    for term in sorted(index.get_vocabulary(field="title")):
        print(
            f"{term}:",
            index.get_postings(term, field="title")
        )



    print("\n2. DESCRIPTION INVERTED INDEX")

    print("\nDescription vocabulary:")
    print(sorted(index.get_vocabulary(field="description")))

    print("\nDescription postings:")

    for term in sorted(index.get_vocabulary(field="description")):
        print(
            f"{term}:",
            index.get_postings(term, field="description")
        )

   
    print("\n3. DOCUMENT FREQUENCY (DF)")

    term = "wizard"

    print(f"\nTerm: {term}")
    print(
        "Title DF:",
        index.get_document_frequency(term, field="title")
    )
    print(
        "Description DF:",
        index.get_document_frequency(term, field="description")
    )



    print("\n4. TERM FREQUENCY (TF)")

    print("\nTerm: young")
    print(
        "B1 description TF:",
        index.get_term_frequency(
            "young", "B1", field="description"
        )
    )

    print(
        "B2 description TF:",
        index.get_term_frequency(
            "young", "B2", field="description"
        )
    )



    print("\n5. DOCUMENT LENGTHS")

    for book_id in ["B1", "B2", "B3"]:
        print(f"\n{book_id}:")
        print(
            "Title length:",
            index.get_document_length(book_id, field="title")
        )
        print(
            "Description length:",
            index.get_document_length(
                book_id, field="description"
            )
        )


    print("\n6. AVERAGE DOCUMENT LENGTH")

    print(
        "Title average length:",
        index.title_average_document_length
    )

    print(
        "Description average length:",
        index.description_average_document_length
    )



    print("\n7. SEARCHING EACH FIELD")

    query = "wizard"

    print(f"\nQuery: {query}")

    print(
        "Title matches:",
        index.search_documents(query, field="title")
    )

    print(
        "Description matches:",
        index.search_documents(query, field="description")
    )

    print(
        "Matches across both fields:",
        index.search_documents(query)
    )


if __name__ == "__main__":
    main()
