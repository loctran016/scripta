"""Truy xuất từng câu qua vector_stores.search và kiểm tra trích dẫn."""

import hashlib
import json
import re
import unicodedata
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from src.core import common
from src.llm.exam_logging import log_print as print
from .books import BookStore, _field
from .preprocess import QuestionItem
from .storage import write_json

RETRIEVAL_VERSION = "v2"


@dataclass(frozen=True)
class Passage:
    text: str
    book_path: str
    score: float


def _normalized(text: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", text)).strip()


def _quote_normalized(text: str) -> tuple[str, list[int]]:
    text = unicodedata.normalize("NFC", text)
    parts, positions = [], []
    cursor = 0
    for match in re.finditer(r"\\text\{([^{}]*)\}", text):
        parts.append(text[cursor:match.start()])
        positions.extend(range(cursor, match.start()))
        parts.append(match.group(1))
        positions.extend(range(match.start(1), match.end(1)))
        cursor = match.end()
    parts.append(text[cursor:])
    positions.extend(range(cursor, len(text)))
    text = "".join(parts)

    kept, kept_positions = [], []
    cursor = 0
    markup = re.compile(r"(?im)^[ \t]*#+[ \t]*|<br\s*/?>|\*\*|__|`|\||\$|\^")
    for match in markup.finditer(text):
        kept.append(text[cursor:match.start()])
        kept_positions.extend(positions[cursor:match.start()])
        cursor = match.end()
    kept.append(text[cursor:])
    kept_positions.extend(positions[cursor:])
    text = "".join(kept)

    normalized, normalized_positions = [], []
    for match in re.finditer(r"\s+|\S", text):
        value = match.group()
        if value.isspace():
            if normalized and normalized[-1] != " ":
                normalized.append(" ")
                normalized_positions.append(kept_positions[match.start()])
        else:
            normalized.append(value)
            normalized_positions.extend(kept_positions[match.start():match.end()])
    if normalized and normalized[-1] == " ":
        normalized.pop()
        normalized_positions.pop()
    return "".join(normalized), normalized_positions


def _is_garbage_passage(text: str) -> bool:
    if (len(re.findall(r"(?m)^\s*-?\s*[A-D][.)]\s", text)) >= 3
            or "CÂU HỎI TỰ LƯỢNG GIÁ" in text.upper()
            or "CHỌN MỘT CÂU ĐÚNG" in text.upper()):
        return True
    if "TÀI LIỆU THAM KHẢO" in text.upper():
        return True
    citation_lines = re.findall(r"(?im)^.*(?:\(\d{4}\)|et al|Nhà xuất bản).*$", text)
    if len(citation_lines) >= 2:
        return True
    abbreviation_rows = re.findall(r"(?m)^\s*\|\s*[A-Z]{1,6}\s*\|[^|\n]*(?:\|.*)?\|\s*$", text)
    return len(abbreviation_rows) >= 3


def _search_cache_path(book: BookStore, query: str, top_k: int) -> Path:
    identity = [RETRIEVAL_VERSION, book.vector_store_id, query, top_k]
    digest = hashlib.sha256(json.dumps(identity, ensure_ascii=False).encode("utf-8")).hexdigest()
    return common.ROOT_DIR / ".cache" / "exam_gpt" / "search" / f"{digest}.json"


def search_question(client: Any, question: QuestionItem, books: list[BookStore], top_k: int,
                    *, force: bool = False, metrics: dict | None = None) -> list[Passage]:
    options = []
    for option in question.options:
        clean_option = re.sub(r"^\s*[A-D]\s*[.)]\s*", "", option, flags=re.I)
        if clean_option.strip().casefold().startswith(("đáp án trống", "đáp án trùng")):
            continue
        options.append(clean_option)
    query = _normalized(" ".join([question.stem, *options]))
    passages: list[Passage] = []
    for book in books:
        path = _search_cache_path(book, query, top_k)
        if not force and path.is_file():
            try:
                passages.extend(Passage(text=row["text"], book_path=str(book.path), score=row["score"])
                                for row in json.loads(path.read_text(encoding="utf-8")))
                continue
            except (OSError, ValueError, TypeError, KeyError):
                pass
        if metrics is not None:
            metrics["search_calls"] = metrics.get("search_calls", 0) + 1
        response = client.vector_stores.search(book.vector_store_id, query=query,
                                               max_num_results=top_k * 2, rewrite_query=False)
        found = []
        for item in _field(response, "data", []):
            score = float(_field(item, "score", 0) or 0)
            for content in _field(item, "content", []):
                text = _field(content, "text", "")
                if isinstance(text, str) and text.strip() and not _is_garbage_passage(text):
                    found.append(Passage(unicodedata.normalize("NFC", text), str(book.path), score))
        found = found[:top_k]
        passages.extend(found)
        write_json(path, [asdict(p) for p in found], reason="lưu kết quả truy xuất sách")
    return passages


def heading_for_quote(path: Path, quote: str) -> str | None:
    try:
        text = unicodedata.normalize("NFC", path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError):
        return None
    normalized, positions = _quote_normalized(text)
    normalized_quote, _ = _quote_normalized(quote)
    index = normalized.find(normalized_quote)
    if index < 0 or not normalized_quote:
        return None
    headings: list[tuple[int, str]] = []
    for match in re.finditer(r"(?m)^(#{1,6})\s+(.+?)\s*#*\s*$", text[:positions[index]]):
        level = len(match.group(1))
        while headings and headings[-1][0] >= level:
            headings.pop()
        headings.append((level, match.group(2).strip()))
    return " > ".join([path.name, *(title for _, title in headings)])


def verify_quote(quote: str | None, source_ids: list[str], sources: dict[str, Passage],
                 allowed: set[str], grounded: bool) -> tuple[str | None, str]:
    if not grounded or not quote:
        return None, "Không có trích dẫn từ sách"
    normalized_quote, _ = _quote_normalized(quote)
    for source_id in source_ids:
        source = sources.get(source_id) if source_id in allowed else None
        normalized_source, _ = _quote_normalized(source.text) if source else ("", [])
        if source and normalized_quote and normalized_quote in normalized_source:
            heading = heading_for_quote(Path(source.book_path), quote)
            if heading:
                return quote, heading
    return None, "Trích dẫn không khớp đoạn đã truy xuất hoặc sách"
