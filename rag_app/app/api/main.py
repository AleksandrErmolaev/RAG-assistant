from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.config import PROJECT_ROOT, settings
from app.pipeline import RagPipeline, get_pipeline
from app.retrieval.retriever import Candidate

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
log = logging.getLogger("app.api")


@asynccontextmanager
async def lifespan(_: FastAPI):
    try:
        get_pipeline()
        log.info("Пайплайн готов")
    except Exception as exc:
        log.error("Пайплайн не поднялся при старте: %s", exc)
    yield


app = FastAPI(title="Ассистент по ЕГЭ/ОГЭ по информатике - RAG API", version="0.2.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=list(settings.cors_allow_origins),
    allow_methods=["*"],
    allow_headers=["*"],
)


def pipeline_or_503() -> RagPipeline:
    try:
        return get_pipeline()
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from None


class SearchOptions(BaseModel):
    k: int = Field(default=settings.default_k, ge=1, le=20)
    filters: dict[str, Any] | None = None
    score_threshold: float | None = Field(default=settings.default_score_threshold)
    use_transform: bool = True
    use_hybrid: bool = True
    use_rerank: bool = True


class RetrieveRequest(SearchOptions):
    question: str = Field(..., min_length=1)


class AskRequest(SearchOptions):
    question: str = Field(..., min_length=1)
    k: int = Field(default=settings.context_fragments, ge=1, le=20)


class Scores(BaseModel):
    final: float
    dense: float | None = None
    bm25: float | None = None
    rrf: float
    rerank: float | None = None
    boosted: bool = False


class RetrievedChunk(BaseModel):
    chunk_id: str
    source: str
    type: str
    title: str
    text: str
    scores: Scores


class QueryInfo(BaseModel):
    original: str
    variants: list[str]
    task_numbers: list[int]
    source_hints: list[str]
    method: str


class RetrieveResponse(BaseModel):
    question: str
    query: QueryInfo
    results: list[RetrievedChunk]
    trace: dict[str, Any]


class ContextFragmentOut(BaseModel):
    index: int
    source: str
    title: str
    type: str
    text: str
    score: float
    also_in: list[str]
    expanded: bool


class AskResponse(BaseModel):
    question: str
    answer: str
    model: str
    found: bool
    warning: str | None = None
    sources: list[str]
    query: QueryInfo
    context: list[ContextFragmentOut]
    context_chars: int
    context_truncated: bool
    trace: dict[str, Any]


def _candidate_out(c: Candidate) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=c.chunk.chunk_id, source=c.chunk.source, type=c.chunk.type,
        title=c.chunk.title, text=c.chunk.text,
        scores=Scores(
            final=c.score, dense=c.dense_score, bm25=c.bm25_score,
            rrf=c.rrf_score, rerank=c.rerank_score, boosted=c.boosted,
        ),
    )


def _query_out(transformed) -> QueryInfo:
    return QueryInfo(
        original=transformed.original, variants=transformed.variants,
        task_numbers=transformed.task_numbers, source_hints=transformed.source_hints,
        method=transformed.method,
    )


@app.get("/health")
def health() -> dict[str, Any]:
    try:
        return {"status": "ok", **get_pipeline().info()}
    except Exception as exc:
        return {"status": "degraded", "detail": str(exc)}


@app.get("/sources")
def sources() -> dict[str, int]:
    pipeline = pipeline_or_503()
    return pipeline.store.distinct_sources()


@app.post("/retrieve", response_model=RetrieveResponse)
def retrieve(payload: RetrieveRequest) -> RetrieveResponse:
    pipeline = pipeline_or_503()
    output = pipeline.retrieve(
        payload.question, k=payload.k, filters=payload.filters,
        score_threshold=payload.score_threshold, use_transform=payload.use_transform,
        use_hybrid=payload.use_hybrid, use_rerank=payload.use_rerank,
    )
    return RetrieveResponse(
        question=payload.question,
        query=_query_out(output.transformed),
        results=[_candidate_out(c) for c in output.candidates],
        trace=output.trace,
    )


@app.post("/ask", response_model=AskResponse)
def ask(payload: AskRequest) -> AskResponse:
    pipeline = pipeline_or_503()
    result = pipeline.ask(
        payload.question, k=payload.k, filters=payload.filters,
        score_threshold=payload.score_threshold, use_transform=payload.use_transform,
        use_hybrid=payload.use_hybrid, use_rerank=payload.use_rerank,
    )
    answer = result.answer
    fragments = result.context.fragments if answer.found else []
    return AskResponse(
        question=payload.question,
        answer=answer.answer,
        model=answer.model,
        found=answer.found,
        warning=answer.warning,
        sources=answer.sources,
        query=_query_out(result.retrieval.transformed),
        context=[
            ContextFragmentOut(
                index=f.index, source=f.source, title=f.title, type=f.type, text=f.text,
                score=f.score, also_in=f.also_in, expanded=f.expanded,
            )
            for f in fragments
        ],
        context_chars=result.context.chars,
        context_truncated=result.context.truncated,
        trace={**result.trace, "dropped_duplicates": result.context.dropped_duplicates},
    )


app.mount("/", StaticFiles(directory=str(PROJECT_ROOT / "frontend"), html=True), name="frontend")
