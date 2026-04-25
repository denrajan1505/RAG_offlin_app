"""
embeddings.py
─────────────
Offline TF-IDF embeddings — no internet, no model downloads needed.
Implements the LangChain Embeddings interface.

Import this file as:
    from embeddings import TFIDFEmbeddings
"""

from __future__ import annotations
import re
import math
import numpy as np
from typing import List
from langchain_core.embeddings import Embeddings

STOPWORDS = {
    "the","and","for","are","was","were","that","this","with","from","have",
    "has","had","but","not","you","all","can","been","they","their","would",
    "could","should","which","when","will","one","its","also","than","then",
    "these","those","into","more","what","your","who","may","any","our",
    "some","just","about","each","such","here","very","how","her","his",
    "upon","over","only","even","both","after","before","during","through",
    "under","between","since","without","around","against","within","along",
    "a","an","of","to","in","is","it","do","at","on","or","as","by",
    "we","he","she","him","if","up","out","no","me","my","us","am",
}


class TFIDFEmbeddings(Embeddings):
    """
    Deterministic offline TF-IDF embeddings.

    Parameters
    ----------
    dim : int
        Output vector dimension (default 512).
    """

    def __init__(self, dim: int = 512):
        self.dim     = dim
        self._idf    = np.ones(dim, dtype=np.float32)
        self._fitted = False

    # ── Tokenisation ──────────────────────────────────────────────────────────

    def _tokenize(self, text: str) -> List[str]:
        tokens = re.findall(r"\b[a-zA-Z]{2,}\b", text.lower())
        return [t for t in tokens if t not in STOPWORDS]

    def _hash_token(self, token: str) -> int:
        h = 0
        for ch in token:
            h = h * 31 + ord(ch)
        return abs((h * 2_654_435_761) % self.dim)

    # ── IDF fitting ───────────────────────────────────────────────────────────

    def _fit(self, texts: List[str]) -> None:
        N  = len(texts)
        df = np.zeros(self.dim, dtype=np.float32)
        for text in texts:
            seen = set(self._hash_token(t) for t in self._tokenize(text))
            for b in seen:
                df[b] += 1
        self._idf    = np.log((N + 1.0) / (df + 1.0)) + 1.0
        self._fitted = True

    # ── Vectorisation ─────────────────────────────────────────────────────────

    def _vectorize(self, text: str) -> List[float]:
        tokens = self._tokenize(text)
        if not tokens:
            return [0.0] * self.dim
        tf = np.zeros(self.dim, dtype=np.float32)
        for tok in tokens:
            tf[self._hash_token(tok)] += 1.0
        tf  /= len(tokens)
        v    = tf * self._idf
        norm = np.linalg.norm(v)
        if norm > 0:
            v /= norm
        return v.tolist()

    # ── LangChain interface ───────────────────────────────────────────────────

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        if not self._fitted:
            self._fit(texts)
        return [self._vectorize(t) for t in texts]

    def embed_query(self, text: str) -> List[float]:
        return self._vectorize(text)