
from src.preprocessing.text_processor import (
    normalize_text,
    tokenize,
    remove_stopwords,
    apply_stemming,
    preprocess
)

text = "The Wizards are discovering magical powers in mysterious worlds!"

print("Original text:")
print(text)

normalized = normalize_text(text)
print("\n1. Normalization:")
print(normalized)

tokens = tokenize(text)
print("\n2. Tokenization:")
print(tokens)

filtered = remove_stopwords(tokens)
print("\n3. Stopword removal:")
print(filtered)

stemmed = apply_stemming(filtered)
print("\n4. Stemming:")
print(stemmed)

print("\nFinal preprocessing:")
print(preprocess(text))
