from __future__ import annotations

import hashlib
import math
from collections import Counter
from typing import List

from langchain_core.embeddings import Embeddings


class LocalHashEmbeddings(Embeddings):
    """Lightweight local embeddings to avoid paid API keys for vectorization."""

    def __init__(self, dimension: int = 384) -> None:
        self.dimension = dimension

    def _tokenize(self, text: str) -> List[str]:
        return [tok for tok in text.lower().split() if tok]

    def _hash_token(self, token: str) -> int:
        digest = hashlib.md5(token.encode("utf-8")).hexdigest()
        return int(digest, 16) % self.dimension

    def _embed(self, text: str) -> List[float]:
        vec = [0.0] * self.dimension
        counts = Counter(self._tokenize(text))

        for token, count in counts.items():
            idx = self._hash_token(token)
            vec[idx] += float(count)

        norm = math.sqrt(sum(x * x for x in vec))
        if norm > 0:
            vec = [x / norm for x in vec]
        return vec

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> List[float]:
        return self._embed(text)
