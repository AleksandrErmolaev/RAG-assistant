from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from typing import Any

from app.chunking.chunker import Chunk
from app.config import settings
from app.text_utils import tokenize


@dataclass
class LexicalHit:
    chunk_id: str
    score: float


class BM25Index:
    def __init__(self, chunks: list[Chunk], k1: float | None = None, b: float | None = None):
        self.k1 = settings.bm25_k1 if k1 is None else k1
        self.b = settings.bm25_b if b is None else b
        self._chunks = chunks
        self._tf: list[Counter[str]] = []
        self._len: list[int] = []
        self._postings: dict[str, list[int]] = {}

        for idx, chunk in enumerate(chunks):
            tokens = tokenize(f"{chunk.title} {chunk.text}")
            tf = Counter(tokens)
            self._tf.append(tf)
            self._len.append(len(tokens))
            for term in tf:
                self._postings.setdefault(term, []).append(idx)

        self._avgdl = (sum(self._len) / len(self._len)) if self._len else 0.0
        n = len(chunks)
        self._idf = {
            term: math.log(1 + (n - len(docs) + 0.5) / (len(docs) + 0.5))
            for term, docs in self._postings.items()
        }

    def __len__(self) -> int:
        return len(self._chunks)

    @staticmethod
    def _matches(chunk: Chunk, filters: dict[str, Any] | None) -> bool:
        if not filters:
            return True
        return all(getattr(chunk, key, None) == value for key, value in filters.items())

    def search(self, query: str, k: int, filters: dict[str, Any] | None = None) -> list[LexicalHit]:
        terms = [t for t in tokenize(query) if t in self._idf]
        if not terms:
            return []

        scores: dict[int, float] = {}
        for term in set(terms):
            idf = self._idf[term]
            for idx in self._postings[term]:
                tf = self._tf[idx][term]
                norm = 1 - self.b + self.b * self._len[idx] / (self._avgdl or 1.0)
                scores[idx] = scores.get(idx, 0.0) + idf * tf * (self.k1 + 1) / (tf + self.k1 * norm)

        ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        hits: list[LexicalHit] = []
        for idx, score in ranked:
            chunk = self._chunks[idx]
            if self._matches(chunk, filters):
                hits.append(LexicalHit(chunk.chunk_id, score))
                if len(hits) >= k:
                    break
        return hits
