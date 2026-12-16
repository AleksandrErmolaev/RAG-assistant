from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from app.chunking.chunker import Chunk, ChunkStore
from app.config import settings
from app.query.transform import QueryTransformer, TransformedQuery
from app.retrieval.fusion import reciprocal_rank_fusion
from app.retrieval.lexical import BM25Index
from app.retrieval.vector_store import VectorStore

SOURCE_HINT_BOOST = 1.35


@dataclass
class Candidate:
    chunk: Chunk
    dense_score: float | None = None
    bm25_score: float | None = None
    rrf_score: float = 0.0
    rerank_score: float | None = None
    boosted: bool = False

    @property
    def score(self) -> float:
        return self.rerank_score if self.rerank_score is not None else self.rrf_score


@dataclass
class RetrievalOutput:
    question: str
    candidates: list[Candidate]
    transformed: TransformedQuery
    trace: dict[str, Any] = field(default_factory=dict)


class Retriever:
    def __init__(
        self,
        embedder,
        store: VectorStore,
        chunk_store: ChunkStore,
        bm25: BM25Index,
        reranker,
        transformer: QueryTransformer | None = None,
    ):
        self._embedder = embedder
        self._store = store
        self._chunk_store = chunk_store
        self._bm25 = bm25
        self._reranker = reranker
        self._transformer = transformer or QueryTransformer()
        self._by_id = {c.chunk_id: c for c in chunk_store.chunks}

    @property
    def reranker_name(self) -> str:
        return self._reranker.name

    def retrieve(
        self,
        question: str,
        k: int | None = None,
        filters: dict[str, Any] | None = None,
        score_threshold: float | None = None,
        use_transform: bool = True,
        use_hybrid: bool | None = None,
        use_rerank: bool = True,
    ) -> RetrievalOutput:
        k = k or settings.default_k
        use_hybrid = settings.hybrid_enabled if use_hybrid is None else use_hybrid
        n = settings.candidates_per_retriever
        trace: dict[str, Any] = {}

        t0 = time.perf_counter()
        if use_transform:
            transformed = self._transformer.transform(question)
        else:
            transformed = TransformedQuery(original=question.strip(), variants=[question.strip()], method="off")
        trace["transform_ms"] = round((time.perf_counter() - t0) * 1000, 1)

        t0 = time.perf_counter()
        rankings: list[tuple[float, list[str]]] = []
        dense_scores: dict[str, float] = {}
        bm25_scores: dict[str, float] = {}

        for i, query in enumerate(transformed.variants):
            variant_weight = 1.0 if i == 0 else 0.7

            vector = self._embedder.encode_query(query)
            dense_hits = self._store.search(vector, n, filters)
            rankings.append((settings.dense_weight * variant_weight, [h.chunk_id for h in dense_hits]))
            for h in dense_hits:
                dense_scores[h.chunk_id] = max(dense_scores.get(h.chunk_id, h.score), h.score)

            if use_hybrid:
                bm25_hits = self._bm25.search(query, n, filters)
                rankings.append((settings.bm25_weight * variant_weight, [h.chunk_id for h in bm25_hits]))
                for h in bm25_hits:
                    bm25_scores[h.chunk_id] = max(bm25_scores.get(h.chunk_id, h.score), h.score)
        trace["search_ms"] = round((time.perf_counter() - t0) * 1000, 1)

        fused = reciprocal_rank_fusion(rankings, k=settings.rrf_k)
        candidates: list[Candidate] = []
        for chunk_id, rrf in fused.items():
            chunk = self._by_id.get(chunk_id)
            if chunk is None:
                continue
            candidate = Candidate(
                chunk=chunk, dense_score=dense_scores.get(chunk_id),
                bm25_score=bm25_scores.get(chunk_id), rrf_score=rrf,
            )
            if self._matches_hints(chunk, transformed.source_hints):
                candidate.rrf_score *= SOURCE_HINT_BOOST
                candidate.boosted = True
            candidates.append(candidate)
        candidates.sort(key=lambda c: c.rrf_score, reverse=True)
        trace["fused_candidates"] = len(candidates)
        trace["dense_hits"] = len(dense_scores)
        trace["bm25_hits"] = len(bm25_scores)

        pool = candidates[: max(settings.rerank_top_n, k)]
        t0 = time.perf_counter()
        reranked = False
        if use_rerank and self._reranker.name != "none" and pool:
            passages = [f"{c.chunk.title}. {c.chunk.text}" for c in pool]
            scores = self._reranker.score(transformed.original, passages)
            for candidate, score in zip(pool, scores):
                candidate.rerank_score = score
            pool.sort(key=lambda c: c.rerank_score, reverse=True)
            reranked = True
        trace["rerank_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        trace["reranker"] = self._reranker.name if reranked else "off"
        trace["hybrid"] = use_hybrid

        final = pool
        if score_threshold is not None:
            final = [c for c in final if c.score >= score_threshold]
        final = final[:k]

        return RetrievalOutput(question=question, candidates=final, transformed=transformed, trace=trace)

    @staticmethod
    def _matches_hints(chunk: Chunk, hints: list[str]) -> bool:
        if not hints:
            return False
        source = chunk.source.lower()
        return any(h.lower() in source for h in hints)
