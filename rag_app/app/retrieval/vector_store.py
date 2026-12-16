from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from qdrant_client import QdrantClient, models

from app.chunking.chunker import ChunkStore
from app.config import settings


@dataclass
class DenseHit:
    chunk_id: str
    score: float


class VectorStore:
    def __init__(self, collection_name: str | None = None):
        self.collection_name = collection_name or settings.qdrant_collection
        if settings.qdrant_url:
            self._client = QdrantClient(url=settings.qdrant_url)
        else:
            Path(settings.qdrant_path).mkdir(parents=True, exist_ok=True)
            self._client = QdrantClient(path=settings.qdrant_path)

    def close(self) -> None:
        self._client.close()

    def collection_exists(self) -> bool:
        return self._client.collection_exists(self.collection_name)

    def recreate_collection(self, dim: int) -> None:
        if self.collection_exists():
            self._client.delete_collection(self.collection_name)
        self._client.create_collection(
            collection_name=self.collection_name,
            vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE),
        )

    def upsert_chunk_store(self, chunk_store: ChunkStore, embeddings: np.ndarray, batch: int = 256) -> int:
        points = [
            models.PointStruct(
                id=idx,
                vector=vector.tolist(),
                payload={
                    "chunk_id": chunk.chunk_id,
                    "source": chunk.source,
                    "type": chunk.type,
                    "title": chunk.title,
                    "parent_id": chunk.parent_id,
                },
            )
            for idx, (chunk, vector) in enumerate(zip(chunk_store.chunks, embeddings))
        ]
        for i in range(0, len(points), batch):
            self._client.upsert(collection_name=self.collection_name, points=points[i:i + batch])
        return self.count()

    def count(self) -> int:
        return self._client.count(collection_name=self.collection_name, exact=True).count

    def distinct_sources(self) -> dict[str, int]:
        counter: Counter[str] = Counter()
        offset = None
        while True:
            points, offset = self._client.scroll(
                collection_name=self.collection_name, limit=1000, offset=offset,
                with_payload=["source"], with_vectors=False,
            )
            counter.update(p.payload["source"] for p in points)
            if offset is None:
                break
        return dict(counter)

    @staticmethod
    def _build_filter(filters: dict[str, Any] | None) -> models.Filter | None:
        if not filters:
            return None
        return models.Filter(must=[
            models.FieldCondition(key=key, match=models.MatchValue(value=value))
            for key, value in filters.items()
        ])

    def search(self, query_vector: np.ndarray, k: int, filters: dict[str, Any] | None = None) -> list[DenseHit]:
        response = self._client.query_points(
            collection_name=self.collection_name,
            query=query_vector.tolist(),
            query_filter=self._build_filter(filters),
            limit=k,
            with_payload=["chunk_id"],
        )
        return [DenseHit(chunk_id=p.payload["chunk_id"], score=float(p.score)) for p in response.points]
