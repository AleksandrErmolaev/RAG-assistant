from __future__ import annotations

import logging
import os
import threading
from dataclasses import dataclass, field
from typing import Any

from app.chunking import ChunkStore
from app.config import settings
from app.context import BuiltContext, ContextBuilder
from app.embeddings.embedder import get_embedder
from app.generation.generator import AnswerGenerator, GeneratedAnswer
from app.indexing import build_index, chunk_store_path, index_is_current
from app.retrieval.lexical import BM25Index
from app.retrieval.reranker import create_reranker
from app.retrieval.retriever import RetrievalOutput, Retriever
from app.retrieval.vector_store import VectorStore

log = logging.getLogger(__name__)


@dataclass
class AskOutput:
    retrieval: RetrievalOutput
    context: BuiltContext
    answer: GeneratedAnswer
    trace: dict[str, Any] = field(default_factory=dict)


class RagPipeline:
    def __init__(self):
        self.embedder = get_embedder()
        self.store = VectorStore()

        current, reason = index_is_current(self.embedder, self.store)
        if not current:
            if os.environ.get("RAG_AUTO_BUILD", "on").lower() == "off":
                raise RuntimeError(f"Индекс не готов ({reason}). Запустите: python scripts/build_index.py")
            log.info("Индекс не готов (%s), строю заново ...", reason)
            build_index(self.embedder, self.store, log=log.info)

        self.chunk_store = ChunkStore.load(chunk_store_path())
        self.bm25 = BM25Index(self.chunk_store.chunks)
        self.reranker = create_reranker()
        self.retriever = Retriever(
            self.embedder, self.store, self.chunk_store, self.bm25, self.reranker,
        )
        self.context_builder = ContextBuilder(self.chunk_store)
        self.generator = AnswerGenerator()

    def info(self) -> dict[str, Any]:
        return {
            "embedder": self.embedder.signature,
            "reranker": self.reranker.name,
            "hybrid": settings.hybrid_enabled,
            "query_transform": settings.query_transform,
            "chunks": len(self.chunk_store.chunks),
            "parents": len(self.chunk_store.parents),
            "built_at": self.chunk_store.meta.get("built_at"),
        }

    def retrieve(self, question: str, **kwargs) -> RetrievalOutput:
        return self.retriever.retrieve(question, **kwargs)

    def ask(self, question: str, k: int | None = None, **kwargs) -> AskOutput:
        retrieval = self.retriever.retrieve(question, k=k or settings.context_fragments, **kwargs)
        context = self.context_builder.build(retrieval.candidates)
        answer = self.generator.generate(question, context)
        return AskOutput(retrieval=retrieval, context=context, answer=answer, trace=retrieval.trace)


_pipeline: RagPipeline | None = None
_lock = threading.Lock()


def get_pipeline() -> RagPipeline:
    global _pipeline
    if _pipeline is None:
        with _lock:
            if _pipeline is None:
                _pipeline = RagPipeline()
    return _pipeline
