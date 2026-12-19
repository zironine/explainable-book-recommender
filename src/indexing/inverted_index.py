from collections import defaultdict
from src.preprocessing.text_processor import preprocess

class InvertedIndex:

    def __init__(self):
        # instead of having the title and description indexed together we keep their indexes separated bc when the user searches for a book title he should be able to find it even if the description doesn't contain any of the terms in the title
        self.title_index = defaultdict(dict)
        self.description_index = defaultdict(dict)

        self.title_document_frequency ={}
        self.description_document_frequency ={}

        self.title_document_lengths ={}
        self.description_document_lengths = {}

        self.title_average_document_length = 0.0
        self.description_average_document_length = 0.0
        
        self.document_count =0
        self.documents = {}
        # Backward compatibility with the previous description-only index
        self.index = self.description_index
        self.document_frequency = self.description_document_frequency
        self.document_lengths = self.description_document_lengths
        self.average_document_length = self.description_average_document_length

    def _index_field(self, text, book_id, field_index, lengths, use_stopwords, use_stemming):
        tokens = preprocess(
            text, use_stopwords = use_stopwords, use_stemming=use_stemming
        )
        lengths[book_id] = len(tokens)

        term_frequency = defaultdict(int)
        for token in tokens:
            term_frequency[token] +=1

        for term, frequency in term_frequency.items():
            field_index[term][book_id] = frequency

    def _calculate_document_frequency(self, field_index):
        return {
            term: len(postings) for term, postings in field_index.items()
        }
    def _calculate_average_length(self,lengths):
        if not lengths:
            return 0.0
        return sum(lengths.values()) / len(lengths)

    def build_index(self,documents, use_stopwords = True, use_stemming = True):
        self.title_index.clear() # reseting index before building it 
        self.description_index.clear()

        self.title_document_frequency.clear()
        self.description_document_frequency.clear()

        self.title_document_lengths.clear()
        self.description_document_lengths.clear()
        self.documents.clear()


        for document in documents:
            book_id = str(document["book_id"])

            if book_id in self.documents:
                raise ValueError(f"Duplicate book ID:{book_id}")
            title = document.get("title", "")
            description = document.get("description", "")

            self.documents[book_id] = document
            # title index
            self._index_field(title, book_id, self.title_index, self.title_document_lengths, use_stopwords, use_stemming)
            # description index
            self._index_field(description, book_id, self.description_index, self.description_document_lengths, use_stopwords, use_stemming)

        self.title_document_frequency.update(self._calculate_document_frequency(self.title_index))

        self.description_document_frequency.update(self._calculate_document_frequency(self.description_index))

        self.title_average_document_length = (self._calculate_average_length(self.title_document_lengths))            
        self.description_average_document_length = (self._calculate_average_length(self.description_document_lengths))

        #     tokens = preprocess(
        #         description, use_stopwords = use_stopwords, use_stemming = use_stemming
        #     )
        #     self.document_lengths[book_id] = len(tokens) # saving the doc length

        #     term_frequency = defaultdict(int)
        #     for token in tokens:
        #         term_frequency[token] +=1

        #     # adding terms and hteir frequencies in the index
        #     for term, frequency in term_frequency.items():
        #         self.index[term][book_id] = frequency

        # # calculating doc frequencies
        # for term, postings in self.index.items():
        #     self.document_frequency[term] = len(postings)

        self.document_count = len(self.documents)
        #keeping old attributes synchronized with the description index
        self.average_document_length = self.description_average_document_length
        # if self.document_count > 0:
        #     total_length = sum(self.document_lengths.values())
        #     self.average_document_length = ( total_length / self.document_count)
        return self
    def get_postings(self,term, field ="description"):
        if field =="title":
            return self.title_index.get(term, {})
        elif field =="description":
            return self.description_index.get(term, {})
        else:
            raise ValueError("field must be 'title' or 'description' ")
    def get_document_frequency(self, term, field="description"):
        if field =="title":
            return self.title_document_frequency.get(term, 0)
        elif field =="description":
            return self.description_document_frequency.get(term,0)
        else:
            raise ValueError("Field must be 'title' or 'description' ")
        
    def get_term_frequency(self,term,book_id, field="description"):
        postings = self.get_postings(term, field)
        return postings.get(str(book_id),0)

    def get_document_length(self,book_id, field="description"):
        book_id = str(book_id)
        if field =="title":
            return self.title_document_lengths.get(book_id, 0)
        elif field =="description":
            return self.description_document_lengths.get(book_id, 0)
        else:
            raise ValueError("Field must be 'title' or 'description' ")
    def get_vocabulary(self, field="description"):
        if field =="title":
            return list(self.title_index.keys())
        elif field =="description":
            return list(self.description_index.keys())
        else:
            raise ValueError("Field must be 'title' or 'description' ")

    def search_documents(self, query, field=None, use_stopwords = True, use_stemming = True):
        query_tokens = preprocess(
            query, use_stopwords = use_stopwords, use_stemming = use_stemming
        )
        matching_documents = set()
        for term in query_tokens:
            if field is None:
                # Search both fields
                matching_documents.update(self.get_postings(term, "title").keys())
                matching_documents.update(self.get_postings(term, "description").keys())
            else:
                matching_documents.update(self.get_postings(term, field).keys())   
        return matching_documents






