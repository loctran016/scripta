"""Truy xuất từng câu qua vector_stores.search và kiểm tra trích dẫn."""

import hashlib
import json
import re
import time
import unicodedata
from bisect import bisect_right
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.core import common
from .books import BookStore, _field
from .events import log_diagnostic, redact
from .preprocess import QuestionItem
from .storage import write_json

RETRIEVAL_VERSION = "v3"

HARD_FILTER = "HARD_FILTER"
SOFT_WARNING = "SOFT_WARNING"

_REF_RE = re.compile(r"\(\d{4}\)|et al|Nhà xuất bản", re.IGNORECASE)
_OUTLINE_RE = re.compile(r"(?m)^\s*-?\s*[A-D][.)]\s")
_ABBREVIATION_ROW_RE = re.compile(r"(?m)^\s*\|\s*[A-Z]{1,6}\s*\|[^|\n]*(?:\|.*)?\|\s*$")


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


def classify_passage(text: str) -> tuple[str | None, str]:
    """HARD_FILTER chỉ cho rác chắc chắn; còn lại SOFT_WARNING để giữ và ghi cảnh báo."""
    upper = text.upper()
    if "CÂU HỎI TỰ LƯỢNG GIÁ" in upper or "CHỌN MỘT CÂU ĐÚNG" in upper:
        return HARD_FILTER, "đề mục tự lượng giá/chọn một câu đúng"
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    citations = [line for line in lines if _REF_RE.search(line)]
    has_references = "TÀI LIỆU THAM KHẢO" in upper
    if has_references and not citations and len(lines) <= 2:
        return HARD_FILTER, "chỉ có mục tài liệu tham khảo"
    if has_references and citations and len(citations) * 2 >= max(1, len(lines)):
        return HARD_FILTER, "phần lớn đoạn là mục tài liệu tham khảo"
    if len(citations) >= 2:
        return SOFT_WARNING, "nhiều dòng trích dẫn/năm"
    if has_references:
        return SOFT_WARNING, "có mục tài liệu tham khảo lẫn trong đoạn"
    if len(_ABBREVIATION_ROW_RE.findall(text)) >= 3:
        return SOFT_WARNING, "bảng ký hiệu viết hoa"
    if len(_OUTLINE_RE.findall(text)) >= 3:
        return SOFT_WARNING, "đoạn dạng đề cương A./B./C."
    return None, ""




def _log_passage(file_key: str | None, question: QuestionItem, book: BookStore,
                 entry: dict[str, Any]) -> None:
    if not file_key:
        return
    verdict = entry.get("filter")
    if verdict is None:
        return
    log_diagnostic(file_key, "retrieval",
                   event="passage_filtered" if verdict == HARD_FILTER else "passage_warning",
                   question_id=question.id, book=book.path.name, book_path=str(book.path),
                   score=entry.get("score"), filter=verdict, reason=entry.get("reason"),
                   preview=str(entry.get("text") or "")[:200],
                   action=("loại đoạn" if verdict == HARD_FILTER else "giữ đoạn, ghi cảnh báo"))


def _search_cache_path(book: BookStore, query: str, top_k: int) -> Path:
    identity = [RETRIEVAL_VERSION, book.vector_store_id, query, top_k]
    digest = hashlib.sha256(json.dumps(identity, ensure_ascii=False).encode("utf-8")).hexdigest()
    return common.ROOT_DIR / ".cache" / "exam_gpt" / "search" / f"{digest}.json"


def _cache_entries(path: Path) -> list[dict[str, Any]] | None:
    try:
        rows = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return None
    if not isinstance(rows, list):
        return None
    entries = []
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("text"), str):
            return None
        verdict, reason = row.get("filter"), row.get("reason", "")
        if verdict not in {HARD_FILTER, SOFT_WARNING, None}:
            verdict, reason = classify_passage(row["text"])
        entries.append({"text": row["text"], "book_path": str(row.get("book_path") or ""),
                        "score": float(row.get("score", 0) or 0),
                        "filter": verdict, "reason": reason})
    return entries


def search_question(client: Any, question: QuestionItem, books: list[BookStore], top_k: int,
                    *, force: bool = False, metrics: dict | None = None,
                    file_key: str | None = None, max_retries: int = 3) -> list[Passage]:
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
        entries = None if force else _cache_entries(path)
        if entries is None:
            if metrics is not None:
                metrics["search_calls"] = metrics.get("search_calls", 0) + 1
            from .solve import _is_retryable_error, _retry_delay

            for attempt in range(max_retries):
                try:
                    response = client.vector_stores.search(
                        book.vector_store_id, query=query, max_num_results=top_k * 2,
                        rewrite_query=False)
                    break
                except Exception as exc:
                    message = redact(str(exc))
                    if not _is_retryable_error(exc) or attempt + 1 >= max_retries:
                        raise RuntimeError(
                            f"Lỗi truy xuất sách {type(exc).__name__}: {message}") from exc
                    log_diagnostic(file_key, "retrieval", event="retry", question_id=question.id,
                                   attempt=attempt + 1, error_class=type(exc).__name__,
                                   message=message)
                    if metrics is not None:
                        metrics["retries"] = metrics.get("retries", 0) + 1
                    time.sleep(_retry_delay(attempt))
            entries = []
            for item in _field(response, "data", []):
                score = float(_field(item, "score", 0) or 0)
                for content in _field(item, "content", []):
                    text = _field(content, "text", "")
                    if not isinstance(text, str) or not text.strip():
                        continue
                    verdict, reason = classify_passage(text)
                    entries.append({"text": unicodedata.normalize("NFC", text),
                                    "book_path": str(book.path), "score": score,
                                    "filter": verdict, "reason": reason})
            write_json(path, entries, reason="lưu kết quả truy xuất sách")
        kept = []
        for entry in entries:
            _log_passage(file_key, question, book, entry)
            if entry["filter"] == HARD_FILTER:
                continue
            kept.append(Passage(entry["text"], entry["book_path"] or str(book.path), entry["score"]))
        passages.extend(kept[:top_k])
    return passages


_BOOK_INDEX_CACHE: dict[tuple[str, int, int], tuple[str, list[int], list[tuple[int, str]]]] = {}
_BOOK_INDEX_LIMIT = 8


def _book_index(path: Path) -> tuple[str, list[int], list[tuple[int, str]]]:
    stat = path.stat()
    key = (str(path), stat.st_mtime_ns, stat.st_size)
    cached = _BOOK_INDEX_CACHE.get(key)
    if cached is not None:
        return cached
    text = unicodedata.normalize("NFC", path.read_text(encoding="utf-8"))
    normalized, positions = _quote_normalized(text)
    headings: list[tuple[int, str]] = []
    stack: list[tuple[int, str]] = []
    for match in re.finditer(r"(?m)^(#{1,6})\s+(.+?)\s*#*\s*$", text):
        level = len(match.group(1))
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, match.group(2).strip()))
        headings.append((match.start(), " > ".join(title for _, title in stack)))
    value = (normalized, positions, headings)
    _BOOK_INDEX_CACHE[key] = value
    if len(_BOOK_INDEX_CACHE) > _BOOK_INDEX_LIMIT:
        _BOOK_INDEX_CACHE.pop(next(iter(_BOOK_INDEX_CACHE)))
    return value


def heading_for_quote(path: Path, quote: str) -> str | None:
    try:
        normalized, positions, headings = _book_index(path)
    except (OSError, UnicodeError):
        return None
    normalized_quote, _ = _quote_normalized(quote)
    index = normalized.find(normalized_quote)
    if index < 0 or not normalized_quote:
        return None
    limit = positions[index]
    offsets = [offset for offset, _ in headings]
    position = bisect_right(offsets, limit) - 1
    if position < 0:
        return path.name
    return " > ".join([path.name, headings[position][1]])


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
