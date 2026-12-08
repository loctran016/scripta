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


@dataclass(frozen=True)
class Passage:
    text: str
    book_path: str
    score: float


def _normalized(text: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", text)).strip()


def _search_cache_path(book: BookStore, query: str, top_k: int) -> Path:
    identity = [book.vector_store_id, query, top_k]
    digest = hashlib.sha256(json.dumps(identity, ensure_ascii=False).encode("utf-8")).hexdigest()
    return common.ROOT_DIR / ".cache" / "exam_gpt" / "search" / f"{digest}.json"


def search_question(client: Any, question: QuestionItem, books: list[BookStore], top_k: int,
                    *, force: bool = False, metrics: dict | None = None) -> list[Passage]:
    query = _normalized(" ".join([question.stem, *question.options]))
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
                                               max_num_results=top_k, rewrite_query=False)
        found = []
        for item in _field(response, "data", []):
            score = float(_field(item, "score", 0) or 0)
            for content in _field(item, "content", []):
                text = _field(content, "text", "")
                if isinstance(text, str) and text.strip():
                    found.append(Passage(unicodedata.normalize("NFC", text), str(book.path), score))
        passages.extend(found)
        write_json(path, [asdict(p) for p in found], reason="lưu kết quả truy xuất sách")
    return passages


def heading_for_quote(path: Path, quote: str) -> str | None:
    try:
        text = unicodedata.normalize("NFC", path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError):
        return None
    normalized, positions = [], []
    for match in re.finditer(r"\s+|\S", text):
        value = " " if match.group().isspace() else match.group()
        if value == " " and (not normalized or normalized[-1] == " "):
            continue
        normalized.append(value)
        positions.append(match.start())
    index = "".join(normalized).find(_normalized(quote))
    if index < 0 or not quote.strip():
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
    normalized_quote = _normalized(quote)
    for source_id in source_ids:
        source = sources.get(source_id) if source_id in allowed else None
        if source and normalized_quote in _normalized(source.text):
            heading = heading_for_quote(Path(source.book_path), quote)
            if heading:
                return unicodedata.normalize("NFC", quote), heading
    return None, "Trích dẫn không khớp đoạn đã truy xuất hoặc sách"
