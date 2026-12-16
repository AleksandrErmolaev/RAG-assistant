from __future__ import annotations

import logging
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.pipeline import get_pipeline

CASES = [
    ("Сколько заданий в экзаменационной работе?", ["27 заданий"]),
    ("Какой элемент содержания проверяет задание 16?", ["№ задания: 16", "рекурсив"]),
    ("Сколько минут отводится на выполнение экзаменационной работы?", ["235 минут"]),
    ("Какой процент учеников правильно решает задание 27?", ["27", "0.21"]),
    ("Какие разделы есть в кодификаторе ОГЭ?", ["раздел 1", "раздел 2"]),
    ("Какие типичные ошибки допускают ученики в программировании?", ["ошибк", "программирован"]),
    ("В каких форматах файлов выдаются данные к заданиям 3, 9, 18, 22?", [".ods"]),
    ("В каком виде хранится задание в банке заданий?", ["json"]),
    ("Насколько сложно задание 6 и что оно проверяет?", ["исполнитель"]),
    ("Что нужно уметь в теме про системы счисления?", ["систем счисления"]),
]

CONFIGS = {
    "dense": dict(use_transform=False, use_hybrid=False, use_rerank=False),
    "dense+bm25 (RRF)": dict(use_transform=False, use_hybrid=True, use_rerank=False),
    "dense+bm25+rerank": dict(use_transform=False, use_hybrid=True, use_rerank=True),
    "full (+query transform)": dict(use_transform=True, use_hybrid=True, use_rerank=True),
}


def first_hit_rank(chunks, needles) -> int | None:
    for rank, chunk in enumerate(chunks, start=1):
        text = chunk.text.lower()
        if all(n.lower() in text for n in needles):
            return rank
    return None


def main(k: int = 5) -> None:
    logging.basicConfig(level=logging.ERROR)
    pipeline = get_pipeline()
    print(f"embedder={pipeline.embedder.signature}  reranker={pipeline.reranker.name}  k={k}  вопросов={len(CASES)}\n")
    print(f"{'конфигурация':<26}{'hit@1':>8}{'hit@' + str(k):>8}{'MRR':>8}")
    for name, options in CONFIGS.items():
        ranks = []
        for question, needles in CASES:
            output = pipeline.retrieve(question, k=k, **options)
            ranks.append(first_hit_rank([c.chunk for c in output.candidates], needles))
        hit1 = sum(r == 1 for r in ranks) / len(ranks)
        hitk = sum(r is not None for r in ranks) / len(ranks)
        mrr = sum(1 / r for r in ranks if r) / len(ranks)
        print(f"{name:<26}{hit1:>8.2f}{hitk:>8.2f}{mrr:>8.2f}")


if __name__ == "__main__":
    main()
