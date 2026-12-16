from __future__ import annotations

from dataclasses import dataclass, field

from app.config import settings
from app.context.builder import BuiltContext
from app.generation.llm import GenerationError, complete, resolve_provider

NO_ANSWER_MARKER = "НЕТ_ОТВЕТА"
NO_ANSWER_TEXT = "Я не знаю: в моих материалах нет ответа на этот вопрос."

SYSTEM_PROMPT = f"""\
Ты - ассистент по подготовке к ЕГЭ/ОГЭ по информатике. Отвечай на вопрос \
ТОЛЬКО на основе пронумерованных фрагментов, приведённых во входном сообщении.

ГЛАВНОЕ ПРАВИЛО: если во фрагментах нет прямого ответа на вопрос (даже если они \
на похожую тему), твой ответ должен состоять ТОЛЬКО из одного слова: \
{NO_ANSWER_MARKER}. Ничего больше не пиши, ничего не додумывай и не отвечай из \
общих знаний. Лучше сказать {NO_ANSWER_MARKER}, чем дать неточный ответ.

Если ответ во фрагментах есть:
- Отвечай кратко и по делу, на русском языке.
- После каждого утверждения ставь ссылку на фрагмент в формате [1], [2].
- Если фрагменты противоречат друг другу - укажи это явно.

Вопросы, не связанные с ЕГЭ/ОГЭ по информатике, тоже получают ответ {NO_ANSWER_MARKER}.\
"""


@dataclass
class GeneratedAnswer:
    answer: str
    model: str
    sources: list[str] = field(default_factory=list)
    found: bool = True
    warning: str | None = None


def _user_message(question: str, context: BuiltContext) -> str:
    return f"Вопрос пользователя: {question}\n\nНайденные фрагменты:\n\n{context.text}"


def _answer_without_llm(context: BuiltContext) -> GeneratedAnswer:
    best = context.fragments[0]
    threshold = settings.no_llm_min_score
    if threshold is not None and best.score < threshold:
        return GeneratedAnswer(NO_ANSWER_TEXT, "без нейросети", [], found=False)
    text = best.text if len(best.text) <= 700 else best.text[:700].rstrip() + "…"
    return GeneratedAnswer(
        answer=f"{text}\n\n[{best.index}] {best.source}",
        model="без нейросети (лучший фрагмент)",
        sources=[best.source],
    )


class AnswerGenerator:
    def generate(self, question: str, context: BuiltContext) -> GeneratedAnswer:
        if not context.fragments:
            return GeneratedAnswer(NO_ANSWER_TEXT, "-", [], found=False)

        if resolve_provider() == "none":
            return _answer_without_llm(context)

        try:
            text, model = complete(SYSTEM_PROMPT, _user_message(question, context))
        except GenerationError as exc:
            fallback = _answer_without_llm(context)
            fallback.warning = f"Нейросеть недоступна, показан лучший найденный фрагмент. {exc}"
            return fallback

        if NO_ANSWER_MARKER in text.upper().replace(" ", "_"):
            return GeneratedAnswer(NO_ANSWER_TEXT, model, [], found=False)

        return GeneratedAnswer(
            answer=text.strip(),
            model=model,
            sources=sorted({f.source for f in context.fragments}),
        )


__all__ = ["AnswerGenerator", "GeneratedAnswer", "GenerationError", "NO_ANSWER_TEXT"]
