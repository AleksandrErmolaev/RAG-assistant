from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

try:
    from dotenv import load_dotenv
except ModuleNotFoundError:
    load_dotenv = None

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if load_dotenv is not None:
    load_dotenv(PROJECT_ROOT / ".env")


def _env(name: str, default: str) -> str:
    value = os.environ.get(name)
    return default if value is None or value.strip() == "" else value.strip()


def _env_int(name: str, default: int) -> int:
    return int(_env(name, str(default)))


def _env_float(name: str, default: float) -> float:
    return float(_env(name, str(default)))


def _env_float_or_none(name: str) -> float | None:
    raw = os.environ.get(name, "").strip()
    return None if raw == "" or raw.lower() == "none" else float(raw)


def _env_path(name: str, default: Path) -> Path:
    raw = _env(name, "")
    if not raw:
        return default
    path = Path(raw)
    return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()


@dataclass(frozen=True)
class Settings:
    data_dir: Path = field(default_factory=lambda: _env_path("RAG_DATA_DIR", PROJECT_ROOT / "data"))
    index_dir: Path = field(default_factory=lambda: _env_path("RAG_INDEX_DIR", PROJECT_ROOT / "index_store"))

    chunk_max_chars: int = field(default_factory=lambda: _env_int("RAG_CHUNK_MAX_CHARS", 900))
    chunk_overlap: int = field(default_factory=lambda: _env_int("RAG_CHUNK_OVERLAP", 100))
    chunk_min_chars: int = field(default_factory=lambda: _env_int("RAG_CHUNK_MIN_CHARS", 40))

    embedding_backend: str = field(default_factory=lambda: _env("RAG_EMBEDDING_BACKEND", "auto"))
    embedding_model_name: str = field(default_factory=lambda: _env("RAG_EMBEDDING_MODEL", "intfloat/multilingual-e5-small"))
    embedding_dim: int = field(default_factory=lambda: _env_int("RAG_EMBEDDING_DIM", 384))
    embedding_query_prefix: str = field(default_factory=lambda: _env("RAG_QUERY_PREFIX", "query: "))
    embedding_document_prefix: str = field(default_factory=lambda: _env("RAG_DOCUMENT_PREFIX", "passage: "))

    ocr_lang: str = field(default_factory=lambda: _env("RAG_OCR_LANG", "rus"))
    ocr_short_text_threshold: int = field(default_factory=lambda: _env_int("RAG_OCR_SHORT_TEXT_THRESHOLD", 30))
    ocr_cyrillic_ratio_gate: float = field(default_factory=lambda: _env_float("RAG_OCR_CYRILLIC_RATIO_GATE", 0.5))
    tesseract_cmd: str | None = field(default_factory=lambda: os.environ.get("RAG_TESSERACT_CMD") or None)

    qdrant_path: str = field(default_factory=lambda: str(_env_path("RAG_QDRANT_PATH", PROJECT_ROOT / "qdrant_storage")))
    qdrant_url: str | None = field(default_factory=lambda: os.environ.get("RAG_QDRANT_URL") or None)
    qdrant_collection: str = field(default_factory=lambda: _env("RAG_QDRANT_COLLECTION", "ege_oge_assistant"))

    default_k: int = field(default_factory=lambda: _env_int("RAG_DEFAULT_K", 5))
    default_score_threshold: float | None = field(default_factory=lambda: _env_float_or_none("RAG_DEFAULT_SCORE_THRESHOLD"))

    hybrid_enabled: bool = field(default_factory=lambda: _env("RAG_HYBRID", "on").lower() != "off")
    candidates_per_retriever: int = field(default_factory=lambda: _env_int("RAG_CANDIDATES", 30))
    rrf_k: int = field(default_factory=lambda: _env_int("RAG_RRF_K", 60))
    dense_weight: float = field(default_factory=lambda: _env_float("RAG_DENSE_WEIGHT", 1.0))
    bm25_weight: float = field(default_factory=lambda: _env_float("RAG_BM25_WEIGHT", 1.0))
    bm25_k1: float = field(default_factory=lambda: _env_float("RAG_BM25_K1", 1.5))
    bm25_b: float = field(default_factory=lambda: _env_float("RAG_BM25_B", 0.75))

    reranker: str = field(default_factory=lambda: _env("RAG_RERANKER", "auto"))
    reranker_model_name: str = field(default_factory=lambda: _env("RAG_RERANKER_MODEL", "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"))
    rerank_top_n: int = field(default_factory=lambda: _env_int("RAG_RERANK_TOP_N", 15))

    query_transform: str = field(default_factory=lambda: _env("RAG_QUERY_TRANSFORM", "rules"))
    max_query_variants: int = field(default_factory=lambda: _env_int("RAG_MAX_QUERY_VARIANTS", 4))

    context_max_chars: int = field(default_factory=lambda: _env_int("RAG_CONTEXT_MAX_CHARS", 6000))
    context_fragments: int = field(default_factory=lambda: _env_int("RAG_GENERATION_K", 5))

    llm_provider: str = field(default_factory=lambda: _env("RAG_LLM_PROVIDER", "auto").lower())
    anthropic_model: str = field(default_factory=lambda: _env("RAG_GENERATION_MODEL", "claude-sonnet-5-5"))
    generation_max_tokens: int = field(default_factory=lambda: _env_int("RAG_GENERATION_MAX_TOKENS", 1024))
    ollama_url: str = field(default_factory=lambda: _env("RAG_OLLAMA_URL", "http://localhost:11434"))
    ollama_model: str = field(default_factory=lambda: _env("RAG_OLLAMA_MODEL", "qwen2.5:3b"))
    no_llm_min_score: float | None = field(default_factory=lambda: _env_float_or_none("RAG_NO_LLM_MIN_SCORE"))

    api_host: str = field(default_factory=lambda: _env("RAG_API_HOST", "0.0.0.0"))
    api_port: int = field(default_factory=lambda: _env_int("RAG_API_PORT", 8000))
    cors_allow_origins: tuple[str, ...] = field(
        default_factory=lambda: tuple(o.strip() for o in _env("RAG_CORS_ORIGINS", "*").split(","))
    )


settings = Settings()
