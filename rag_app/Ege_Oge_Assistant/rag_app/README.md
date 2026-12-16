# Ассистент по ЕГЭ/ОГЭ по информатике

RAG-приложение: отвечает на вопросы по кодификаторам, спецификациям, демоверсиям, методическим материалам и банку заданий. Бэкенд на FastAPI, фронтенд статический, векторное хранилище Qdrant (локальный режим).

## Пайплайн

```
вопрос
  -> трансформация запроса        app/query/transform.py
  -> dense-поиск (e5 + Qdrant)    app/embeddings, app/retrieval/vector_store.py
  -> BM25                         app/retrieval/lexical.py
  -> слияние RRF                  app/retrieval/fusion.py
  -> реранкинг (cross-encoder)    app/retrieval/reranker.py
  -> сборка контекста             app/context/builder.py
  -> генерация ответа             app/generation
```

Индексация: `ingestion/parsers.py` (txt, md, docx, pdf, csv, OCR для сканов) -> `chunking/chunker.py` (parent-child) -> эмбеддинги -> Qdrant + `index_store/chunk_store.json` (родительские блоки и данные для BM25).

## Установка

Python 3.10+.

```bash
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

Для OCR сканов нужен Tesseract с русским языком (`tesseract-ocr-rus`). Без него сканы пропускаются, остальное работает. На Windows путь к `tesseract.exe` можно указать в `RAG_TESSERACT_CMD`.

## Запуск

```bash
uvicorn app.api.main:app --port 8000
```

При первом старте индекс строится автоматически (парсинг, чанкинг, эмбеддинги, загрузка в Qdrant), это занимает несколько минут и требует интернета для скачивания моделей с Hugging Face. Затем приложение доступно на `http://localhost:8000`, документация API на `/docs`.

Индекс можно построить отдельно, остановив сервер (локальный Qdrant блокируется одним процессом):

```bash
python scripts/build_index.py
```

Индекс пересобирается сам, если сменилась модель эмбеддингов или параметры чанкинга. Автосборку отключает `RAG_AUTO_BUILD=off`.

## Генерация ответа

`RAG_LLM_PROVIDER`:

- `ollama` — локальная модель (`ollama pull qwen2.5:3b`), по умолчанию;
- `anthropic` — нужен `ANTHROPIC_API_KEY`, модель в `RAG_GENERATION_MODEL`;
- `none` — без нейросети, ответом служит лучший фрагмент;
- `auto` — Anthropic при наличии ключа, иначе `none`.

Если выбранный провайдер недоступен, `/ask` возвращает лучший найденный фрагмент с предупреждением, а не ошибку.

## Настройки (.env)

| Переменная | По умолчанию | Назначение |
|---|---|---|
| `RAG_EMBEDDING_BACKEND` | `auto` | `auto`, `sentence-transformers` или `hashing` (запасной, без скачивания моделей) |
| `RAG_EMBEDDING_MODEL` | `intfloat/multilingual-e5-small` | модель эмбеддингов |
| `RAG_CHUNK_MAX_CHARS` / `RAG_CHUNK_OVERLAP` | 900 / 100 | размер чанка и перекрытие |
| `RAG_HYBRID` | `on` | включить BM25 + RRF |
| `RAG_CANDIDATES` | 30 | кандидатов от каждого поисковика |
| `RAG_RRF_K` | 60 | константа RRF |
| `RAG_RERANKER` | `auto` | `auto`, `cross-encoder`, `lexical`, `none` |
| `RAG_RERANKER_MODEL` | `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` | модель реранкера |
| `RAG_RERANK_TOP_N` | 15 | сколько кандидатов переранжировать |
| `RAG_QUERY_TRANSFORM` | `rules` | `rules`, `llm` (правила + переписывание LLM), `off` |
| `RAG_CONTEXT_MAX_CHARS` | 6000 | бюджет контекста для LLM |
| `RAG_GENERATION_K` | 5 | максимум фрагментов в контексте |

`RAG_EMBEDDING_BACKEND=auto` при недоступности модели молча не деградирует: в лог пишется предупреждение, а `/health` показывает, какой эмбеддер реально используется. То же для реранкера.

## API

`POST /ask`

```json
{
  "question": "Какой элемент содержания проверяет задание 16?",
  "k": 5,
  "filters": {"source": "task_bank.docx"},
  "use_transform": true,
  "use_hybrid": true,
  "use_rerank": true
}
```

Ответ содержит `answer`, `context` (пронумерованные фрагменты), `query` (варианты запроса после трансформации) и `trace` (кандидаты, тайминги этапов).

`POST /retrieve` — только поиск, с оценками каждого этапа (`dense`, `bm25`, `rrf`, `rerank`).
`GET /sources` — документы в индексе. `GET /health` — состояние и активные модели.

## Оценка качества

```bash
python scripts/evaluate.py
```

Сравнивает четыре конфигурации (dense; dense+BM25; +реранкинг; +трансформация запроса) по hit@1, hit@5 и MRR на наборе вопросов из `scripts/evaluate.py`.

## Ограничения

- Реальные модели (e5, cross-encoder) скачиваются с Hugging Face при первом запуске; офлайн работают только запасные `hashing` и `lexical`, качество ниже.
- Сканы без русского пакета Tesseract не индексируются: OCR-текст с долей кириллицы ниже порога отбрасывается.
- Идентичные страницы в документах разных лет сливаются на этапе сборки контекста, но в `/retrieve` приходят отдельно.
- Набор вопросов для оценки небольшой, порогов `score_threshold` по умолчанию нет.
