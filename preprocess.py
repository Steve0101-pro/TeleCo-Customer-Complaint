import numpy as np
import nltk
from sklearn.base import BaseEstimator, TransformerMixin
import numpy as np
from gensim.models import Word2Vec
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

def preprocess_text(text):
    lemmatizer = WordNetLemmatizer()
    tokens = [w for w in text.split() if w not in ENGLISH_STOP_WORDS]
    return [lemmatizer.lemmatize(w) for w in tokens]

class Word2VecVectorizer(BaseEstimator, TransformerMixin):
    def __init__(self, vector_size=100, window=5, min_count=1, workers=4):
        self.vector_size = vector_size
        self.window = window
        self.min_count = min_count
        self.workers = workers
        self.model = None
    
    def preprocess(self, text):
        lemmatizer = WordNetLemmatizer()
        tokens = [w for w in text.split() if w not in ENGLISH_STOP_WORDS]
        return [lemmatizer.lemmatize(w) for w in tokens]

    def fit(self, X, y=None):
        tokenized = [self.preprocess(text) for text in X]
        self.model = Word2Vec(
            sentences=tokenized,
            vector_size=self.vector_size,
            window=self.window,
            min_count=self.min_count,
            workers=self.workers,
            seed=42
        )
        return self
    
    def transform(self, X):
        vectors = []
        for text in X:
            tokens = self.preprocess(text)
            vecs = [self.model.wv[w] for w in tokens if w in self.model.wv]
            if vecs:
                vectors.append(np.mean(vecs, axis=0))
            else:
                vectors.append(np.zeros(self.vector_size))
        return np.array(vectors)