# snds don't u dare change anything here without asking first i cannot handle another broken code or I WILL drop out 
import re
import unicodedata 
from nltk.stem import PorterStemmer 
from nltk.corpus import stopwords

stemmer  = PorterStemmer()

STOPWORDS = set(stopwords.words("english"))

def normalize_text(text):

    if not isinstance(text, str):
        return ""

    text  = unicodedata.normalize("NFKC", text) # just to make sure everything is noramlized to it;s simple form for exmaple a circled number to a normal number the c in copyrights to a normal c
    text = text.lower()
    text = re.sub(r"\s+", " ", text)

    return text.strip()

def tokenize(text):
    normalized = normalize_text(text)

    tokens = re.findall(r"[a-z]+", normalized)

    return tokens

def remove_stopwords(tokens):
    return[
        word for word in tokens if word not in STOPWORDS
    ]

def apply_stemming(tokens):
    return [
        stemmer.stem(word) for word in tokens
    ]

def preprocess(text, use_stopwords =True, use_stemming = True):
        tokens = tokenize(text)

        if use_stopwords:
            tokens = remove_stopwords(tokens)

        if use_stemming:
            tokens = apply_stemming(tokens)

        return tokens