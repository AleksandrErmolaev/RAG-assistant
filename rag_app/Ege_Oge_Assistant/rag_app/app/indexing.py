from __future__ import annotations

import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from app.chunking import ChunkStore, build_chunks
from app.config import settings
from app.ingestion import parse_corpus
from app.retrieval.vector_store import VectorStore

CHUNK_STORE_FILE = "chunk_store.json"


def chunk_store_path() -> Path:
    return settings.index_dir / CHUNK_STORE_FILE


def _chunk_params() -> dict:
    return {
        "chunk_max_chars": settings.chunk_max_chars,
        "chunk_overlap": settings.chunk_overlap,
        "chunk_min_chars": settings.chunk_min_chars,
    }


def index_is_current(embedder, store: VectorStore) -> tuple[bool, str]:
    path = chunk_store_path()
    if not path.exists():
        return False, "файл chunk_store.json не найден"
    if not store.collection_exists():
        return False, "коллекция Qdrant не найдена"
    try:
        meta = ChunkStore.load(path).meta
    except Exception as exc:
        return False, f"chunk_store.json повреждён ({exc.__class__.__name__})"
    if meta.get("embedding_signature") != embedder.signature:
        return False, f"индекс построен другой моделью ({meta.get('embedding_signature')} != {embedder.signature})"
    for key, value in _chunk_params().items():
        if meta.get(key) != value:
            return False, f"изменён параметр {key}"
    if store.count() != meta.get("n_chunks"):
        return False, "число точек в Qdrant не совпадает с числом чанков"
    return True, "ok"


def build_index(embedder, store: VectorStore, log: Callable[[str], None] = print) -> ChunkStore:
    log(f"[1/4] Парсинг корпуса из {settings.data_dir} ...")
    documents, skipped = parse_corpus()
    log(f"      документов: {len(documents)}, пропущено: {skipped}")
    for doc in documents:
        if doc.metadata.get("ocr_used"):
            log(f"      [OCR] {doc.source}: lang={doc.metadata.get('ocr_lang')}")

    log("[2/4] Чанкинг (parent-child) ...")
    chunk_store = build_chunks(documents)
    log(f"      parents: {len(chunk_store.parents)}, chunks: {len(chunk_store.chunks)}")
    if not chunk_store.chunks:
        raise RuntimeError(f"В {settings.data_dir} не нашлось текста для индексации.")

    log(f"[3/4] Эмбеддинги ({embedder.signature}) ...")
    started = time.perf_counter()
    vectors = embedder.encode_documents([c.text for c in chunk_store.chunks])
    log(f"      dim={embedder.dimension}, время: {time.perf_counter() - started:.1f} с")

    log(f"[4/4] Загрузка в Qdrant (collection={settings.qdrant_collection}) ...")
    store.recreate_collection(dim=embedder.dimension)
    count = store.upsert_chunk_store(chunk_store, vectors)
    if count != len(chunk_store.chunks):
        raise RuntimeError(f"В Qdrant {count} точек, ожидалось {len(chunk_store.chunks)}.")

    chunk_store.meta = {
        "embedding_signature": embedder.signature,
        "dimension": embedder.dimension,
        "n_chunks": count,
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        **_chunk_params(),
    }
    chunk_store.save(chunk_store_path())
    log(f"      готово: {count} точек")
    return chunk_store
