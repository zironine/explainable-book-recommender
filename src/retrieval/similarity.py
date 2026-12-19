import math

class Similarity:
    @staticmethod
    def cosine_similarity(vector_a, vector_b):

        if not vector_a or not vector_b:
            return 0.0
        # calculating the dot product
        dot_product = sum(
            weight_a *vector_b.get(term, 0.0) for term, weight_a in vector_a.items()
        )
        # calculating the euclidena norm
        norm_a = math.sqrt(sum(weight ** 2 for weight in vector_a.values()))
        norm_b = math.sqrt(sum(weight ** 2 for weight in vector_b.values()))

        if  norm_a == 0 or norm_b == 0:
            return 0.0
        return dot_product / (norm_a * norm_b)

