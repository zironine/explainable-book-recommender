from collections import defaultdict
from src.preprocessing.text_processor import preprocess

class InvertedIndex:

    def __init__(self):
        self.index = defaultdict(dict)
        self.document_frequency ={}
        self.document_lengths ={}
        self.document_count =0

        self.average_document_length = 0.0
        self.documents = {}

    def build_index(self,documents, use_stopwords = True, use_stemming = True):
        self.index = defaultdict(dict) # reseting index before building it 
        self.document_frequency ={}
        self.document_lengths ={}
        self.document_count =0
        self.average_document_length = 0.0
        self.documents = {}

        for document in documents:
            book_id = str(document["book_id"])
            description = document.get("description", "")

            if book_id in self.documents:
                raise ValueError(f"Duplicate book ID:{book_id}")

            self.documents[book_id] = document
            tokens = preprocess(
                description, use_stopwords = use_stopwords, use_stemming = use_stemming
            )
            self.document_lengths[book_id] = len(tokens) # saving the doc length

            term_frequency = defaultdict(int)
            for token in tokens:
                term_frequency[token] +=1

            # adding terms and hteir frequencies in the index
            for term, frequency in term_frequency.items():
                self.index[term][book_id] = frequency

        # calculating doc frequencies
        for term, postings in self.index.items():
            self.document_frequency[term] = len(postings)

        self.document_count = len(self.documents)
        if self.document_count > 0:
            total_length = sum(self.document_lengths.values())
            self.average_document_length = ( total_length / self.document_count)
        return self
    def get_postings(self,term):
        return self.index.get(term, {})
    def get_document_frequency(self, term):
        return self.document_frequency.get(term, 0)

    def get_term_frequency(self,term,book_id):
        return self.index.get(term, {}).get(str(book_id),0)

    def get_document_length(self,book_id):
        return self.document_lengths.get(str(book_id), 0)
    def get_vocabulary(self):
        return list(self.index.keys())

    def search_documents(self, query, use_stopwords = True, use_stemming = True):
        query_tokens = preprocess(
            query, use_stopwords = use_stopwords, use_stemming = use_stemming
        )
        matching_documents = set()
        for term in query_tokens:
            matching_documents.update(self.get_postings(term).keys())
        return matching_documents






