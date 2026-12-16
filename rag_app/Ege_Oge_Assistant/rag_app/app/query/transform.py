from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field

from app.config import settings

log = logging.getLogger(__name__)

_TASK_PATTERNS = [
    re.compile(r"(?:задани[еяюи]|задач[аиуе]|номер|№)\s*(?:№|номер)?\s*(\d{1,2})\b", re.IGNORECASE),
    re.compile(r"\b(\d{1,2})\s*-?\s*(?:е|й|ое|ого|м|ом)?\s*(?:задани|задач)", re.IGNORECASE),
]

_YEAR_RE = re.compile(r"\b(20[2-3]\d)\b")

_PHRASE_EXPANSIONS: list[tuple[re.Pattern, str]] = [
    (re.compile(r"сколько\s+(?:всего\s+)?задани", re.I), "количество заданий структура экзаменационной работы части"),
    (re.compile(r"сколько\s+(?:дается\s+|даётся\s+|отводится\s+)?времени|как\s+долго|длительност|продолжительност", re.I),
     "продолжительность экзамена минут"),
    (re.compile(r"сколько\s+балл|максимальн\w*\s+балл|первичн\w*\s+балл", re.I),
     "максимальный первичный балл за выполнение работы"),
    (re.compile(r"что\s+(?:можно|разрешено|нельзя)|(?:можно|разрешено)\s+ли|калькулятор|пользоваться", re.I),
     "дополнительные материалы и оборудование разрешено использовать"),
    (re.compile(r"критери|как\s+оценива|оценивани|проверя(?:ют|ется)", re.I), "система оценивания критерии"),
    (re.compile(r"что\s+нового|изменени|отличи", re.I), "изменения в КИМ по сравнению с предыдущим годом"),
    (re.compile(r"уровн\w*\s+сложност|сложн", re.I), "уровень сложности базовый повышенный высокий"),
    (re.compile(r"част[ьи]\s*[12]|краткий\s+ответ|развернут|развёрнут", re.I), "часть 1 краткий ответ часть 2 развернутый ответ"),
    (re.compile(r"ошибк", re.I), "типичные ошибки учеников"),
    (re.compile(r"процент|стат|доля\s+выполн|выполня\w+\s+(?:на|лучше|хуже)|сложнее\s+всего", re.I),
     "процент выполнения задания статистика"),
]

_TERM_SYNONYMS: dict[str, str] = {
    "питон": "Python",
    "паскаль": "Pascal",
    "кегэ": "компьютерный ЕГЭ",
    "ким": "контрольные измерительные материалы",
    "кодификатор": "перечень элементов содержания",
    "демоверсия": "демонстрационный вариант",
    "демка": "демонстрационный вариант",
    "спецификация": "спецификация контрольных измерительных материалов",
    "двоичная": "двоичная система счисления",
    "рекурсия": "рекурсивные алгоритмы",
    "excel": "электронные таблицы",
    "эксель": "электронные таблицы",
    "таблицы истинности": "алгебра логики логические выражения",
    "системы счисления": "позиционные системы счисления перевод",
}

_SOURCE_HINTS: list[tuple[re.Pattern, list[str]]] = [
    (re.compile(r"демо|демонстрац", re.I), ["демо", "demo"]),
    (re.compile(r"специфик", re.I), ["спец"]),
    (re.compile(r"кодификатор", re.I), ["кодиф", "kodifikator"]),
    (re.compile(r"\bогэ\b", re.I), ["oge", "огэ"]),
    (re.compile(r"банк\s+задани", re.I), ["task_bank"]),
    (re.compile(r"методическ", re.I), ["metodicheskie", "ivsh"]),
]

_REWRITE_SYSTEM = (
    "Ты помогаешь поисковой системе по документам ЕГЭ/ОГЭ по информатике (кодификаторы, "
    "спецификации, демоверсии, методические материалы, банк заданий). Перепиши вопрос "
    "пользователя в 2 разных коротких поисковых запроса на русском: используй официальную "
    "терминологию экзаменационных документов, раскрой сокращения, не отвечай на вопрос. "
    "Выведи ровно 2 строки, по одному запросу на строку, без нумерации и пояснений."
)


@dataclass
class TransformedQuery:
    original: str
    variants: list[str]
    task_numbers: list[int] = field(default_factory=list)
    years: list[str] = field(default_factory=list)
    source_hints: list[str] = field(default_factory=list)
    method: str = "none"

    @property
    def all_queries(self) -> list[str]:
        return self.variants


def _normalize(text: str) -> str:
    text = text.replace("\u00a0", " ").replace("№", "№ ")
    return re.sub(r"\s+", " ", text).strip()


def _extract_task_numbers(text: str) -> list[int]:
    found: list[int] = []
    for pattern in _TASK_PATTERNS:
        for match in pattern.finditer(text):
            number = int(match.group(1))
            if 1 <= number <= 27 and number not in found:
                found.append(number)
    return found


def _expand_terms(text: str) -> str:
    lowered = text.lower()
    additions: list[str] = []
    for pattern, expansion in _PHRASE_EXPANSIONS:
        if pattern.search(text):
            additions.append(expansion)
    for term, synonym in _TERM_SYNONYMS.items():
        if term in lowered and synonym.lower() not in lowered:
            additions.append(synonym)
    return " ".join(dict.fromkeys(additions))


def _dedupe(queries: list[str], limit: int) -> list[str]:
    seen: set[str] = set()
    unique: list[str] = []
    for q in queries:
        key = re.sub(r"\W+", " ", q.lower()).strip()
        if key and key not in seen:
            seen.add(key)
            unique.append(q)
    return unique[:limit]


class QueryTransformer:
    def __init__(self, mode: str | None = None):
        self.mode = (mode or settings.query_transform).lower()

    def _rule_variants(self, question: str, task_numbers: list[int]) -> list[str]:
        variants = [question]
        expansion = _expand_terms(question)
        if expansion:
            variants.append(f"{question} {expansion}")
        for number in task_numbers[:2]:
            variants.append(f"Задание {number}. {question}")
        return variants

    def _llm_variants(self, question: str) -> list[str]:
        from app.generation.llm import GenerationError, complete, resolve_provider

        if resolve_provider() == "none":
            return []
        try:
            text, _ = complete(_REWRITE_SYSTEM, question, max_tokens=120)
        except GenerationError as exc:
            log.warning("LLM-переписывание запроса недоступно: %s", exc)
            return []
        lines = [re.sub(r"^[\-\d\.\)\s]+", "", line).strip() for line in text.splitlines()]
        return [line for line in lines if 3 < len(line) < 300][:2]

    def transform(self, question: str) -> TransformedQuery:
        question = _normalize(question)
        if self.mode in {"off", "none"}:
            return TransformedQuery(original=question, variants=[question], method="off")

        task_numbers = _extract_task_numbers(question)
        years = _YEAR_RE.findall(question)
        hints = [hint for pattern, hs in _SOURCE_HINTS if pattern.search(question) for hint in hs]
        hints += years

        variants = self._rule_variants(question, task_numbers)
        method = "rules"
        if self.mode == "llm":
            llm_variants = self._llm_variants(question)
            if llm_variants:
                variants = [question] + llm_variants + variants[1:]
                method = "rules+llm"

        return TransformedQuery(
            original=question,
            variants=_dedupe(variants, settings.max_query_variants),
            task_numbers=task_numbers,
            years=years,
            source_hints=hints,
            method=method,
        )
