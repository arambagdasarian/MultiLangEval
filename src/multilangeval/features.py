"""Bag-of-words features and drift measures (Chapter 4, Lecture 12)."""

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Keep one-letter words ("a", "I"); the scikit-learn default drops them.
TOKEN = r"(?u)\b\w+\b"


def paired_tfidf_similarity(originals: list[str], variants: list[str]) -> np.ndarray:
    """Cosine similarity between each original and its transformed version.

    The TF-IDF vocabulary and IDF weights are fit on both sets together, so the
    numbers are comparable across translation methods only when the same
    documents are passed in. Stop words are kept: function words are where much
    of the stylistic signal lives.
    """
    vec = TfidfVectorizer(lowercase=True, sublinear_tf=True, token_pattern=TOKEN)
    M = vec.fit_transform(list(originals) + list(variants))
    n = len(originals)
    return np.asarray(
        [cosine_similarity(M[i], M[n + i])[0, 0] for i in range(n)]
    )


def count_matrices(*groups: list[str], min_df: int = 5):
    """Word-count matrices for several groups of documents on a shared
    vocabulary. Returns (list of sparse matrices, vocabulary array)."""
    vec = CountVectorizer(lowercase=True, min_df=min_df, token_pattern=TOKEN)
    vec.fit([doc for g in groups for doc in g])
    return [vec.transform(g) for g in groups], vec.get_feature_names_out()
