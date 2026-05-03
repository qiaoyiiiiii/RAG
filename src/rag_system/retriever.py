from __future__ import annotations

from typing import List

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .schemas import DocumentChunk, RetrievedChunk


class TfidfRetriever:
    def __init__(self) -> None:
        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.doc_matrix = None
        self.chunks: List[DocumentChunk] = []

    def fit(self, chunks: List[DocumentChunk]) -> None:
        if not chunks:
            raise ValueError("Cannot fit retriever with empty chunk list.")
        self.chunks = chunks
        self.doc_matrix = self.vectorizer.fit_transform([c.text for c in chunks])

    def search(self, query: str, top_k: int = 3) -> List[RetrievedChunk]:
        if self.doc_matrix is None:
            raise RuntimeError("Retriever is not fitted. Call fit() first.")
        query_vec = self.vectorizer.transform([query])
        scores = cosine_similarity(query_vec, self.doc_matrix).flatten()
        best_indices = np.argsort(scores)[::-1][:top_k]
        return [
            RetrievedChunk(chunk=self.chunks[i], score=float(scores[i])) for i in best_indices
        ]
