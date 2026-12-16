from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable

from app.config import settings
from app.ingestion.parsers import ParsedDocument
from app.text_utils import cyrillic_ratio


@dataclass
class ParentBlock:
    parent_id: str
    source: str
    type: str
    title: str
    text: str


@dataclass
class Chunk:
    chunk_id: str
    parent_id: str
    source: str
    type: str
    title: str
    text: str
    is_split: bool
    order: int = 0
    row_index: int | None = None


@dataclass
class ChunkStore:
    parents: dict[str, ParentBlock] = field(default_factory=dict)
    chunks: list[Chunk] = field(default_factory=list)
    meta: dict = field(default_factory=dict)

    def parent_of(self, chunk_id: str) -> ParentBlock | None:
        for chunk in self.chunks:
            if chunk.chunk_id == chunk_id:
                return self.parents.get(chunk.parent_id)
        return None

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "meta": self.meta,
            "parents": [asdict(p) for p in self.parents.values()],
            "chunks": [asdict(c) for c in self.chunks],
        }
        path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "ChunkStore":
        raw = json.loads(path.read_text(encoding="utf-8"))
        store = cls(meta=raw.get("meta", {}))
        store.parents = {p["parent_id"]: ParentBlock(**p) for p in raw["parents"]}
        store.chunks = [Chunk(**c) for c in raw["chunks"]]
        return store


def _new_parent(store: ChunkStore, source: str, unit_type: str, title: str, text: str) -> str:
    digest = hashlib.sha1(f"{source}|{unit_type}|{title}|{text[:120]}".encode("utf-8")).hexdigest()[:8]
    suffix = 0
    parent_id = digest
    while parent_id in store.parents and store.parents[parent_id].text != text:
        suffix += 1
        parent_id = f"{digest}{suffix}"
    store.parents[parent_id] = ParentBlock(parent_id, source, unit_type, title, text)
    return parent_id


def _recursive_split(text: str, max_chars: int, overlap: int) -> list[str]:
    if len(text) <= max_chars:
        return [text]
    pieces: list[str] = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + max_chars, n)
        if end < n:
            boundary = max(text.rfind("\n\n", start, end), text.rfind(". ", start, end))
            if boundary > start + max_chars // 2:
                end = boundary + 1
        pieces.append(text[start:end].strip())
        if end >= n:
            break
        start = max(end - overlap, start + 1)
    return [p for p in pieces if p]


def _append_chunk(store: ChunkStore, **kwargs) -> None:
    kwargs["order"] = len(store.chunks)
    store.chunks.append(Chunk(**kwargs))


def _add_text_unit(store: ChunkStore, source: str, unit_type: str, title: str, text: str) -> None:
    text = text.strip()
    if len(text) < settings.chunk_min_chars:
        return
    parent_id = _new_parent(store, source, unit_type, title, text)
    pieces = _recursive_split(text, settings.chunk_max_chars, settings.chunk_overlap)
    for i, piece in enumerate(pieces):
        _append_chunk(
            store, chunk_id=f"{parent_id}-{i}", parent_id=parent_id, source=source,
            type=unit_type, title=title, text=piece, is_split=len(pieces) > 1,
        )


def _add_table_unit(store: ChunkStore, source: str, title: str, rows: list[list[str]]) -> None:
    if not rows:
        return
    headers, data_rows = rows[0], rows[1:]
    full_text = "\n".join([" | ".join(headers)] + [" | ".join(r) for r in data_rows])
    if len(full_text) < settings.chunk_min_chars:
        return
    parent_id = _new_parent(store, source, "table", title, full_text)

    if len(full_text) <= settings.chunk_max_chars:
        _append_chunk(
            store, chunk_id=f"{parent_id}-0", parent_id=parent_id, source=source,
            type="table", title=title, text=full_text, is_split=False,
        )
        return

    for i, row in enumerate(data_rows):
        row_text = ", ".join(f"{h}: {v}" for h, v in zip(headers, row) if h or v)
        if len(row_text) < 10:
            continue
        _append_chunk(
            store, chunk_id=f"{parent_id}-row{i}", parent_id=parent_id, source=source,
            type="table_row", title=title, text=row_text, is_split=True, row_index=i,
        )


def _chunk_txt(store: ChunkStore, doc: ParsedDocument) -> None:
    text = doc.text
    if re.search(r"^Раздел \d+\.", text, flags=re.MULTILINE):
        for part in re.split(r"(?=^Раздел \d+\.)", text, flags=re.MULTILINE):
            part = part.strip()
            if not part:
                continue
            match = re.match(r"(Раздел \d+\. .+)", part)
            _add_text_unit(store, doc.source, "section", match.group(1) if match else "Преамбула", part)
    else:
        _add_text_unit(store, doc.source, "note", doc.source, text)


def _chunk_md(store: ChunkStore, doc: ParsedDocument) -> None:
    title = doc.source
    for part in re.split(r"(?=^#{1,3} )", doc.text, flags=re.MULTILINE):
        part = part.strip()
        if not part:
            continue
        heading = re.match(r"^#{1,3} (.+)", part)
        if heading:
            title = heading.group(1)
        _add_text_unit(store, doc.source, "section", title, part)


def _chunk_docx(store: ChunkStore, doc: ParsedDocument) -> None:
    title = doc.source
    buffer: list[str] = []

    def flush() -> None:
        if buffer:
            _add_text_unit(store, doc.source, "paragraph_group", title, "\n\n".join(buffer))
            buffer.clear()

    for block in doc.blocks:
        if block["type"] == "paragraph":
            style = block.get("style") or ""
            if style.startswith(("Heading", "Title")):
                flush()
                title = block["text"]
            else:
                buffer.append(block["text"])
        else:
            flush()
            _add_table_unit(store, doc.source, f"Таблица в разделе «{title}»", block["rows"])
    flush()


def _chunk_pdf(store: ChunkStore, doc: ParsedDocument) -> None:
    for block in doc.blocks:
        if block["type"] == "text":
            if block.get("ocr") and cyrillic_ratio(block["text"]) < settings.ocr_cyrillic_ratio_gate:
                continue
            for part in re.split(r"(?=Задание \d+\.)", block["text"]):
                part = part.strip()
                if not part:
                    continue
                match = re.match(r"(Задание \d+\.)", part)
                title = match.group(1) if match else f"Текст, стр. {block.get('page')}"
                _add_text_unit(store, doc.source, "task" if match else "page_text", title, part)
        else:
            _add_table_unit(store, doc.source, f"Таблица, стр. {block.get('page')}", block["rows"])


def _chunk_csv(store: ChunkStore, doc: ParsedDocument) -> None:
    for block in doc.blocks:
        _add_table_unit(store, doc.source, f"Таблица {doc.source}", block["rows"])


def build_chunks(documents: Iterable[ParsedDocument]) -> ChunkStore:
    store = ChunkStore()
    for doc in documents:
        if doc.format == ".md":
            _chunk_md(store, doc)
        elif doc.format == ".txt":
            _chunk_txt(store, doc)
        elif doc.format == ".csv":
            _chunk_csv(store, doc)
        elif doc.format == ".docx":
            _chunk_docx(store, doc)
        elif doc.format == ".pdf":
            _chunk_pdf(store, doc)
    return store
