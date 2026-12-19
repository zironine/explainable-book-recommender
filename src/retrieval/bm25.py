import math
from collections import Counter

class BM25:
    def __init__(self, inverted_index, k1 = 1.5, k2 = 100, b=0.75):
        if k1<0:
            raise ValueError("k1 cannot be negative.")
        if k2<0:
            raise ValueError("k2 cannot be negative.")

        if not 0 <= b <= 1:
            raise ValueError("b must be between 0 and 1.")

        self.inverted_index = inverted_index
        self.k1 = k1
        self.k2 = k2
        self.b = b
    def calculate_idf(self, term, field="description"):

        n = self.inverted_index.document_count
        if n == 0:
            return 0.0

        df = self.inverted_index.get_document_frequency(term, field= field)
        if df == 0:
            return 0.0
        return math.log(1 +(n - df +0.5)/(df + 0.5))

    def calculate_document_tf_factor(self, tf, document_length, average_length):
        if tf == 0 or average_length ==0:
            return 0.0
        k = self.k1 * ( 1- self.b + self.b * document_length/average_length)
        return ((self.k1 + 1)*tf) / (k+tf)

    def calculate_query_tf_factor(self, query_frequency):
        if query_frequency == 0:
            return 0.0
        return ( (self.k2 + 1)* query_frequency/ (self.k2 + query_frequency))

    def calculate_score(self, query_tokens, book_id, field="description"):
        if field == "title":
            average_length = ( self.inverted_index.title_average_document_length)
        elif field == "description":
            average_length = (self.inverted_index.description_average_document_length)
        else:
            raise ValueError("field must be 'title' or 'description'")

        document_length =(self.inverted_index.get_document_length(book_id, field=field))

        if document_length == 0 or average_length == 0:
            return 0.0

        query_frequencies = Counter(query_tokens)
        score =0.0
        for term, query_frequency in query_frequencies.items():
            tf = self.inverted_index.get_term_frequency(term, book_id, field =field)
            if tf == 0:
                continue
            idf = self.calculate_idf(term, field)
            document_factor = self.calculate_document_tf_factor(tf, document_length, average_length)
            query_factor = self.calculate_query_tf_factor(query_frequency)
            score += idf*document_factor * query_factor
        return score