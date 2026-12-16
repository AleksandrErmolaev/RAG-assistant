from __future__ import annotations

import re
from functools import lru_cache

try:
    import snowballstemmer
    _stemmer = snowballstemmer.stemmer("russian")
except ModuleNotFoundError:
    _stemmer = None

_TOKEN_RE = re.compile(r"[a-zа-яё0-9]+", re.IGNORECASE)

STOPWORDS = frozenset(
    "и в во не что он на я с со как а то все она так его но да ты к у же вы за бы по "
    "только ее мне было вот от меня еще нет о из ему теперь когда даже ну вдруг ли если "
    "уже или ни быть был него до вас нибудь опять уж вам ведь там потом себя ничего ей "
    "может они тут где есть надо ней для мы тебя их чем была сам чтоб без будто чего раз "
    "тоже себе под будет ж тогда кто этот того потому этого какой совсем ним здесь этом "
    "один почти мой тем чтобы нее сейчас были куда зачем всех никогда можно при наконец "
    "два об другой хоть после над больше тот через эти нас про всего них какая много "
    "разве три эту моя впрочем хорошо свою этой перед иногда лучше чуть том нельзя такой "
    "им более всегда конечно всю между такое какие которые который которая которое".split()
)


@lru_cache(maxsize=100_000)
def _stem(word: str) -> str:
    if _stemmer is None or not re.search(r"[а-яё]", word):
        return word
    return _stemmer.stemWord(word)


def tokenize(text: str, drop_stopwords: bool = True) -> list[str]:
    tokens = []
    for raw in _TOKEN_RE.findall(text.lower().replace("ё", "е")):
        if drop_stopwords and raw in STOPWORDS:
            continue
        tokens.append(_stem(raw))
    return tokens


def cyrillic_ratio(text: str) -> float:
    letters = [ch for ch in text if ch.isalpha()]
    if not letters:
        return 0.0
    cyr = sum(1 for ch in letters if "а" <= ch.lower() <= "я" or ch.lower() == "ё")
    return cyr / len(letters)
