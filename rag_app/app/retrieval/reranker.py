from __future__ import annotations

import logging
import math
import re

from app.config import settings
from app.text_utils import tokenize

log = logging.getLogger(__name__)


class CrossEncoderReranker:
    def __init__(self, model_name: str):
        from sentence_transformers import CrossEncoder

        self.name = f"cross-encoder:{model_name}"
        self._model = CrossEncoder(model_name)

    def score(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        raw = self._model.predict([(query, p) for p in passages], show_progress_bar=False)
        return [1.0 / (1.0 + math.exp(-float(x))) for x in raw]


class LexicalReranker:
    name = "lexical-overlap"

    def score(self, query: str, passages: list[str]) -> list[float]:
        q_tokens = tokenize(query)
        if not q_tokens:
            return [0.0] * len(passages)
        q_set = set(q_tokens)
        q_bigrams = set(zip(q_tokens, q_tokens[1:]))
        q_numbers = set(re.findall(r"\d+", query))
        scores = []
        for passage in passages:
            p_tokens = tokenize(passage)
            p_set = set(p_tokens)
            coverage = len(q_set & p_set) / len(q_set)
            bigram_hit = len(q_bigrams & set(zip(p_tokens, p_tokens[1:]))) / len(q_bigrams) if q_bigrams else 0.0
            p_numbers = set(re.findall(r"\d+", passage))
            number_hit = len(q_numbers & p_numbers) / len(q_numbers) if q_numbers else 0.0
            density = min(1.0, len(q_set & p_set) / max(8, len(p_set) ** 0.5))
            scores.append(0.55 * coverage + 0.2 * bigram_hit + 0.15 * number_hit + 0.1 * density)
        return scores


class NoReranker:
    name = "none"

    def score(self, query: str, passages: list[str]) -> list[float]:
        return [0.0] * len(passages)


def create_reranker(mode: str | None = None):
    mode = (mode or settings.reranker).lower()
    if mode in {"none", "off"}:
        return NoReranker()
    if mode == "lexical":
        return LexicalReranker()
    if mode in {"cross-encoder", "cross_encoder", "ce"}:
        return CrossEncoderReranker(settings.reranker_model_name)
    try:
        return CrossEncoderReranker(settings.reranker_model_name)
    except Exception as exc:
        log.warning(
            "Cross-encoder %s недоступен (%s). Использую лексический реранкер.",
            settings.reranker_model_name, exc.__class__.__name__,
        )
        return LexicalReranker()
