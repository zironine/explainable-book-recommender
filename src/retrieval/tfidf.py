import math

class TFIDF:
    def __init__(self, inverted_index):
        self.inverted_index = inverted_index

    def calculate_idf(self, term, field="description"):
        # smoothed idf (log(N+1) /(Df +1)) +1
        n = self.inverted_index.document_count
        if n==0:
            return 0.0
        df = self.inverted_index.get_document_frequency(term, field=field)
        return math.log((n+1)/(df+1)) +1

    def calculate_tf(self, term, book_id, field="description"):
        return self.inverted_index.get_term_frequency(term, book_id, field=field)

    def calculate_tfidf(self, term, book_id, field="description"):
        tf = self.calculate_tf(term, book_id, field)
        idf = self.calculate_idf(term, field)
        return tf * idf

    def build_query_vector(self, query_tokens, field="description"):
        frequencies = {}
        for term in query_tokens:
            frequencies[term] = frequencies.get(term, 0) +1
        return {
            term:tf *self.calculate_idf(term, field) for term ,tf in frequencies.items()
        }