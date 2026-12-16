from __future__ import annotations

from dataclasses import dataclass, field

from app.chunking.chunker import ChunkStore
from app.config import settings
from app.retrieval.retriever import Candidate
from app.text_utils import tokenize

PARENT_EXPAND_LIMIT = 2200
DEDUP_JACCARD = 0.85


@dataclass
class ContextFragment:
    index: int
    source: str
    title: str
    type: str
    text: str
    score: float
    chunk_ids: list[str]
    also_in: list[str] = field(default_factory=list)
    expanded: bool = False


@dataclass
class BuiltContext:
    fragments: list[ContextFragment]
    text: str
    chars: int
    truncated: bool = False
    dropped_duplicates: int = 0


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    cut = text[:limit]
    for sep in (". ", "\n", "; ", ", ", " "):
        pos = cut.rfind(sep)
        if pos > limit * 0.6:
            cut = cut[: pos + 1]
            break
    return cut.rstrip() + " […]"


class ContextBuilder:
    def __init__(self, chunk_store: ChunkStore):
        self._chunk_store = chunk_store

    def _group_by_parent(self, candidates: list[Candidate]) -> list[list[Candidate]]:
        groups: dict[str, list[Candidate]] = {}
        for candidate in candidates:
            groups.setdefault(candidate.chunk.parent_id, []).append(candidate)
        return list(groups.values())

    def _group_text(self, group: list[Candidate]) -> tuple[str, bool]:
        first = group[0].chunk
        parent = self._chunk_store.parents.get(first.parent_id)
        is_row_group = all(c.chunk.type == "table_row" for c in group)

        if is_row_group:
            ordered = sorted(group, key=lambda c: c.chunk.row_index or 0)
            return "\n".join(c.chunk.text for c in ordered), False

        if parent is not None and len(parent.text) <= PARENT_EXPAND_LIMIT:
            if any(c.chunk.is_split for c in group) or len(group) > 1:
                return parent.text, True
            return group[0].chunk.text, False

        ordered = sorted(group, key=lambda c: c.chunk.order)
        return "\n[…]\n".join(c.chunk.text for c in ordered), False

    def build(
        self,
        candidates: list[Candidate],
        max_fragments: int | None = None,
        max_chars: int | None = None,
    ) -> BuiltContext:
        max_fragments = max_fragments or settings.context_fragments
        max_chars = max_chars or settings.context_max_chars

        groups = self._group_by_parent(candidates)
        groups.sort(key=lambda g: max(c.score for c in g), reverse=True)

        fragments: list[ContextFragment] = []
        token_sets: list[set[str]] = []
        dropped = 0
        used = 0
        truncated = False

        for group in groups:
            if len(fragments) >= max_fragments:
                break
            text, expanded = self._group_text(group)
            tokens = set(tokenize(text))

            duplicate_of = next(
                (i for i, existing in enumerate(token_sets) if _jaccard(tokens, existing) >= DEDUP_JACCARD),
                None,
            )
            first = group[0].chunk
            if duplicate_of is not None:
                dropped += 1
                if first.source != fragments[duplicate_of].source:
                    fragments[duplicate_of].also_in.append(first.source)
                continue

            remaining = max_chars - used
            if remaining < 200:
                truncated = True
                break
            if len(text) > remaining:
                text = _truncate(text, remaining)
                truncated = True

            fragments.append(ContextFragment(
                index=len(fragments) + 1,
                source=first.source,
                title=first.title,
                type=first.type,
                text=text,
                score=max(c.score for c in group),
                chunk_ids=[c.chunk.chunk_id for c in group],
                expanded=expanded,
            ))
            token_sets.append(tokens)
            used += len(text)

        prompt_text = "\n\n".join(self._format(f) for f in fragments)
        return BuiltContext(
            fragments=fragments, text=prompt_text, chars=len(prompt_text),
            truncated=truncated, dropped_duplicates=dropped,
        )

    @staticmethod
    def _format(fragment: ContextFragment) -> str:
        where = fragment.source if fragment.title in {"", fragment.source} else f"{fragment.source} · {fragment.title}"
        if fragment.also_in:
            where += f" (то же в: {', '.join(fragment.also_in)})"
        return f"[{fragment.index}] {where}\n{fragment.text}"
