from src.preprocessing.text_processor import preprocess, normalize_text
from src.retrieval.tfidf import TFIDF
from src.retrieval.similarity import Similarity
from src.retrieval.bm25 import BM25

class SearchEngine:

    def __init__(self,inverted_index,model ="tfidf", title_weight = 0.6, description_weight =0.4, use_stopwords = True, use_stemming = True, k1 =1.5, k2=100, b=0.75):
        if model not in ("tfidf", "bm25"):
            raise ValueError("model must be 'tfidf' or 'bm25'")
        if title_weight < 0 or description_weight <0:
            raise ValueError("Fields weights cannot be negative")
        total_weight = title_weight + description_weight
        if total_weight == 0:
            raise ValueError("At least one field weight must be postive.")

        # normalizing weights tso they sum to 1
        self.inverted_index = inverted_index
        self.model = model
        self.title_weight = title_weight / total_weight
        self.description_weight = description_weight / total_weight
        self.use_stopwords = use_stopwords
        self.use_stemming = use_stemming
        self.tfidf = TFIDF(inverted_index)
        self.bm25 = BM25(inverted_index, k1=k1, k2=k2, b=b)
        self.similarity = Similarity()

    def _calculate_tfidf_score(self, query_tokens, book_id, field):
        query_vector = self.tfidf.build_query_vector(query_tokens, field=field)
        document_vector = {}
        for term in query_vector:
            weight = self.tfidf.calculate_tfidf(term, book_id, field=field)
            if weight > 0:
                document_vector[term] = weight
        return self.similarity.cosine_similarity(query_vector, document_vector)
    # def _build_document_vector(self, query_tokens, book_id, field):
    #     vector = {}
    #     for term in query_tokens:
    #         weight = self.tfidf.calculate_tfidf(term, book_id, field=field)
    #         if weight > 0:
    #             vector[term] = weight
    #     return vector

    def _calculate_field_score(self, query_tokens, book_id, field):
        if self.model == "tfidf":
            return self._calculate_tfidf_score(query_tokens, book_id, field)
        return self.bm25.calculate_score(query_tokens, book_id, field)
        # query_vector = self.tfidf.build_query_vector(query_tokens, field=field)
        # document_vector = self._build_document_vector(query_tokens, book_id, field)
        # return self.similarity.cosine_similarity( query_vector, document_vector)

    def _get_matched_terms(self, query_tokens, book_id, field):
        return [
            term for term in set(query_tokens) if self.inverted_index.get_term_frequency(term, book_id, field=field) > 0
        ]

    def search(self, query, top_k =10):
        if not isinstance(query, str):
            raise TypeError("Query must be a string")
        if top_k <= 0:
            raise ValueError("top_k must be positive")

        if not query.strip():
            return []

        query_tokens = preprocess(
            query, use_stopwords= self.use_stopwords, use_stemming = self.use_stemming
        )
        if not query_tokens:
            return []
        title_candidates = self.inverted_index.search_documents(query, field="title", use_stopwords=  self.use_stopwords, use_stemming = self.use_stemming)
        description_candidates = self.inverted_index.search_documents(query, field="description",use_stopwords= self.use_stopwords, use_stemming = self.use_stemming)

        candidate_ids = title_candidates | description_candidates
        results = []


        normalized_query = normalize_text(query)
        for book_id in candidate_ids:
            book = self.inverted_index.documents[book_id]
            title_score = self._calculate_field_score(query_tokens, book_id, "title")
            description_score = self._calculate_field_score(query_tokens, book_id, "description")
            combined_score =( self.title_weight * title_score + self.description_weight * description_score)

            #detecting exact title match
            normalized_title = normalize_text(book.get("title", ""))
            exact_title_match = (normalized_query == normalized_title and normalized_title != "")

            #explaining the result
            matched_title_terms = self._get_matched_terms(query_tokens, book_id, "title")
            matched_description_terms = self._get_matched_terms(query_tokens, book_id, "description")

            results.append({
                "book_id" : book_id,
                "title": book.get("title", ""),
                "description": book.get("description", ""),
                "genre": book.get("genre", ""),
                "score": combined_score,
                "title_score": title_score,
                "description_score": description_score,
                "exact_title_match" : exact_title_match,
                "matched_title_terms":matched_title_terms,
                "matched_description_terms":matched_description_terms

            })
            # exact tile matches come first, and then relevance score
        results.sort(
            key=lambda result: (
                result["exact_title_match"],
                result["score"],
                result["book_id"]
            ),
            reverse= True
        )
        return results[:top_k]