from __future__ import annotations

import csv
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pdfplumber
import pytesseract
from docx import Document
from docx.table import Table as DocxTable
from docx.text.paragraph import Paragraph
from PIL import Image

from app.config import settings

try:
    import pymupdf as fitz
except ModuleNotFoundError:
    import fitz

log = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".txt", ".md", ".docx", ".pdf", ".csv"}

if settings.tesseract_cmd:
    pytesseract.pytesseract.tesseract_cmd = settings.tesseract_cmd


@dataclass
class ParsedDocument:
    source: str
    format: str
    parser: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)
    blocks: list[dict[str, Any]] = field(default_factory=list)


def _dehyphenate(text: str) -> str:
    return re.sub(r"(?<=[а-яёa-z])-\n(?=[а-яёa-z])", "", text)


def _clean_cell(text: str | None) -> str:
    return re.sub(r"\s+", " ", _dehyphenate(text or "")).strip()


def parse_txt_or_md(path: Path) -> ParsedDocument:
    return ParsedDocument(
        source=path.name,
        format=path.suffix.lower(),
        parser="pathlib",
        text=path.read_text(encoding="utf-8", errors="ignore"),
    )


CSV_COLUMN_ALIASES = {
    "task_id": "номер задания",
    "topic": "тема",
    "difficulty": "уровень сложности",
    "correct_rate_2025": "доля правильных ответов, процент выполнения 2025",
}


def parse_csv(path: Path) -> ParsedDocument:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = [[_clean_cell(cell) for cell in row] for row in csv.reader(handle) if any(row)]
    if rows:
        rows[0] = [f"{CSV_COLUMN_ALIASES[h]} ({h})" if h in CSV_COLUMN_ALIASES else h for h in rows[0]]
    return ParsedDocument(
        source=path.name,
        format=".csv",
        parser="csv",
        text="\n".join(" | ".join(row) for row in rows),
        metadata={"rows": max(len(rows) - 1, 0)},
        blocks=[{"type": "table", "rows": rows}],
    )


def _parse_docx_blocks(path: Path) -> list[dict[str, Any]]:
    document = Document(str(path))
    blocks: list[dict[str, Any]] = []
    for item in document.iter_inner_content():
        if isinstance(item, Paragraph):
            text = item.text.strip()
            if text:
                blocks.append({
                    "type": "paragraph",
                    "text": text,
                    "style": item.style.name if item.style else None,
                })
        elif isinstance(item, DocxTable):
            blocks.append({
                "type": "table",
                "rows": [[_clean_cell(cell.text) for cell in row.cells] for row in item.rows],
            })
    return blocks


def parse_docx(path: Path) -> ParsedDocument:
    blocks = _parse_docx_blocks(path)
    parts: list[str] = []
    for block in blocks:
        if block["type"] == "paragraph":
            parts.append(block["text"])
        else:
            parts.extend(" | ".join(row) for row in block["rows"])
    return ParsedDocument(
        source=path.name,
        format=".docx",
        parser="python-docx",
        text="\n\n".join(parts),
        metadata={
            "paragraphs": sum(b["type"] == "paragraph" for b in blocks),
            "tables": sum(b["type"] == "table" for b in blocks),
        },
        blocks=blocks,
    )


def _ocr_pdf_page(path: Path, page_index: int, lang: str) -> tuple[str, str | None]:
    pdf_doc = fitz.open(str(path))
    try:
        pixmap = pdf_doc[page_index].get_pixmap(dpi=300)
        image = Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)
    finally:
        pdf_doc.close()

    try:
        return pytesseract.image_to_string(image, lang=lang), lang
    except pytesseract.TesseractNotFoundError:
        log.warning("tesseract не найден, OCR пропущен для %s", path.name)
        return "", None
    except pytesseract.TesseractError:
        log.warning("Языковой пакет '%s' не установлен, OCR для %s идёт на eng", lang, path.name)
        try:
            return pytesseract.image_to_string(image, lang="eng"), "eng"
        except pytesseract.TesseractError:
            return "", None


def parse_pdf(path: Path) -> ParsedDocument:
    blocks: list[dict[str, Any]] = []
    page_texts: list[str] = []
    tables_found = 0
    ocr_used = False
    ocr_lang_used: str | None = None

    with pdfplumber.open(str(path)) as pdf:
        pages_total = len(pdf.pages)
        for page_id, page in enumerate(pdf.pages, start=1):
            text = _dehyphenate((page.extract_text() or "").strip())

            page_ocr = False
            if len(text) < settings.ocr_short_text_threshold:
                ocr_text, used_lang = _ocr_pdf_page(path, page_id - 1, settings.ocr_lang)
                ocr_text = ocr_text.strip()
                if used_lang and len(ocr_text) > len(text):
                    text = ocr_text
                    page_ocr = ocr_used = True
                    ocr_lang_used = used_lang

            if text:
                blocks.append({"type": "text", "page": page_id, "text": text, "ocr": page_ocr})

            for table in page.extract_tables():
                cleaned = [[_clean_cell(cell) for cell in row] for row in table]
                blocks.append({"type": "table", "page": page_id, "rows": cleaned})
                tables_found += 1

            page_texts.append(text)

    return ParsedDocument(
        source=path.name,
        format=".pdf",
        parser="pdfplumber+tesseract" if ocr_used else "pdfplumber",
        text="\n\n".join(t for t in page_texts if t),
        metadata={
            "pages": pages_total,
            "tables": tables_found,
            "ocr_used": ocr_used,
            "ocr_lang": ocr_lang_used,
        },
        blocks=blocks,
    )


def parse_document(path: Path) -> ParsedDocument:
    suffix = path.suffix.lower()
    if suffix in {".txt", ".md"}:
        return parse_txt_or_md(path)
    if suffix == ".csv":
        return parse_csv(path)
    if suffix == ".docx":
        return parse_docx(path)
    if suffix == ".pdf":
        return parse_pdf(path)
    raise ValueError(f"Формат не поддерживается: {suffix}")


def parse_corpus(data_dir: Path | None = None) -> tuple[list[ParsedDocument], list[str]]:
    data_dir = Path(data_dir or settings.data_dir)
    documents: list[ParsedDocument] = []
    skipped: list[str] = []

    for path in sorted(data_dir.iterdir()):
        if not path.is_file():
            continue
        if path.suffix.lower() in SUPPORTED_EXTENSIONS:
            try:
                documents.append(parse_document(path))
            except Exception as exc:
                log.error("Не удалось разобрать %s: %s", path.name, exc)
                skipped.append(f"{path.name} (ошибка: {exc})")
        else:
            skipped.append(path.name)

    return documents, skipped
