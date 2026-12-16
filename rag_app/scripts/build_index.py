from __future__ import annotations

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.embeddings.embedder import get_embedder
from app.indexing import build_index
from app.retrieval.vector_store import VectorStore


def main() -> None:
    logging.basicConfig(level=logging.WARNING)
    embedder = get_embedder()
    store = VectorStore()
    build_index(embedder, store)
    store.close()
    print("\nГотово. Запуск: uvicorn app.api.main:app --port 8000")


if __name__ == "__main__":
    main()
