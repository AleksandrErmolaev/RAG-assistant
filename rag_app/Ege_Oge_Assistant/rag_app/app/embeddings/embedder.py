from __future__ import annotations

import logging
import zlib

import numpy as np

from app.config import settings
from app.text_utils import tokenize

log = logging.getLogger(__name__)


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str, device: str | None = None):
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self._model = SentenceTransformer(model_name, device=device)
        self.signature = f"st:{model_name}"

    @property
    def dimension(self) -> int:
        return int(self._model.get_sentence_embedding_dimension())

    def encode_documents(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        prefixed = [settings.embedding_document_prefix + t for t in texts]
        return self._model.encode(
            prefixed, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=False,
        ).astype("float32")

    def encode_query(self, question: str) -> np.ndarray:
        return self._model.encode(
            settings.embedding_query_prefix + question, normalize_embeddings=True,
        ).astype("float32")


class HashingEmbedder:
    def __init__(self, dim: int = 384):
        self._dim = dim
        self.model_name = "hashing-bow"
        self.signature = f"hashing:{dim}"

    @property
    def dimension(self) -> int:
        return self._dim

    def _vectorize(self, text: str) -> np.ndarray:
        vec = np.zeros(self._dim, dtype="float32")
        tokens = tokenize(text)
        grams = tokens + [f"{a}_{b}" for a, b in zip(tokens, tokens[1:])]
        for gram in grams:
            h = zlib.crc32(gram.encode("utf-8"))
            sign = 1.0 if (h >> 31) & 1 else -1.0
            vec[h % self._dim] += sign
        vec = np.sign(vec) * np.log1p(np.abs(vec))
        norm = np.linalg.norm(vec)
        return vec / norm if norm else vec

    def encode_documents(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        return np.stack([self._vectorize(t) for t in texts]) if texts else np.zeros((0, self._dim), "float32")

    def encode_query(self, question: str) -> np.ndarray:
        return self._vectorize(question)


Embedder = SentenceTransformerEmbedder | HashingEmbedder


def create_embedder(backend: str | None = None):
    backend = (backend or settings.embedding_backend).lower()
    if backend == "hashing":
        return HashingEmbedder(settings.embedding_dim)
    if backend in {"sentence-transformers", "st"}:
        return SentenceTransformerEmbedder(settings.embedding_model_name)
    try:
        return SentenceTransformerEmbedder(settings.embedding_model_name)
    except Exception as exc:
        log.warning(
            "Модель %s недоступна (%s). Использую запасной hashing-эмбеддер: "
            "качество семантического поиска будет заметно ниже.",
            settings.embedding_model_name, exc.__class__.__name__,
        )
        return HashingEmbedder(settings.embedding_dim)


_embedder = None


def get_embedder():
    global _embedder
    if _embedder is None:
        _embedder = create_embedder()
    return _embedder
