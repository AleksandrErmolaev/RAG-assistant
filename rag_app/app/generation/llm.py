from __future__ import annotations

import json
import urllib.error
import urllib.request

from app.config import settings


class GenerationError(RuntimeError):
    pass


def resolve_provider() -> str:
    import os

    provider = settings.llm_provider
    if provider == "auto":
        return "anthropic" if os.environ.get("ANTHROPIC_API_KEY") else "none"
    if provider not in {"anthropic", "ollama", "none"}:
        raise GenerationError(
            f"Неизвестный RAG_LLM_PROVIDER={provider!r}. Допустимо: auto, anthropic, ollama, none."
        )
    return provider


def _call_anthropic(system: str, user: str, max_tokens: int) -> tuple[str, str]:
    import os

    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise GenerationError("Не задан ANTHROPIC_API_KEY.")
    try:
        import anthropic
    except ModuleNotFoundError as exc:
        raise GenerationError("Не установлен пакет anthropic (pip install anthropic).") from exc

    try:
        response = anthropic.Anthropic().messages.create(
            model=settings.anthropic_model,
            max_tokens=max_tokens,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
    except anthropic.APIError as exc:
        raise GenerationError(f"Ошибка Anthropic API: {exc}") from exc
    text = "".join(block.text for block in response.content if block.type == "text")
    return text, settings.anthropic_model


def _call_ollama(system: str, user: str, max_tokens: int) -> tuple[str, str]:
    base_url = settings.ollama_url.rstrip("/")
    payload = json.dumps({
        "model": settings.ollama_model,
        "stream": False,
        "options": {"temperature": 0, "num_predict": max_tokens},
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    }).encode("utf-8")
    request = urllib.request.Request(
        f"{base_url}/api/chat", data=payload, headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=180) as response:
            data = json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
        raise GenerationError(
            f"Ollama недоступна по адресу {base_url} ({exc}). Проверьте, что Ollama запущена "
            f"и модель скачана: ollama pull {settings.ollama_model}"
        ) from exc
    return data["message"]["content"], f"ollama:{settings.ollama_model}"


def complete(system: str, user: str, max_tokens: int | None = None) -> tuple[str, str]:
    provider = resolve_provider()
    max_tokens = max_tokens or settings.generation_max_tokens
    if provider == "anthropic":
        return _call_anthropic(system, user, max_tokens)
    if provider == "ollama":
        return _call_ollama(system, user, max_tokens)
    raise GenerationError("LLM-провайдер не настроен (RAG_LLM_PROVIDER=none).")
