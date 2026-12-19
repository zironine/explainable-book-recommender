
from src.retrieval.similarity import Similarity


similarity = Similarity()

# Identical vectors
a = {"wizard": 1.0, "magic": 2.0}
b = {"wizard": 1.0, "magic": 2.0}

print("Identical:", similarity.cosine_similarity(a, b))

# Partially overlapping vectors
a = {"wizard": 1.0, "magic": 2.0}
b = {"wizard": 1.0, "dragon": 2.0}

print("Partial overlap:", similarity.cosine_similarity(a, b))

# No shared terms
a = {"wizard": 1.0}
b = {"dragon": 1.0}

print("No overlap:", similarity.cosine_similarity(a, b))

# Empty vector
print("Empty:", similarity.cosine_similarity({}, b))
