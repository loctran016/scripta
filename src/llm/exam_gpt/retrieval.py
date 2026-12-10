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
from . import bm25
from .books import BookStore, _field, resolve_book_path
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




def _log_passage(file_key: str | None, question_ids: list[str], book_path: str,
                 entry: dict[str, Any]) -> None:
    if not file_key:
        return
    verdict = entry.get("filter")
    if verdict is None:
        return
    question_id = question_ids[0] if len(question_ids) == 1 else question_ids
    log_diagnostic(file_key, "retrieval",
                   event="passage_filtered" if verdict == HARD_FILTER else "passage_warning",
                   question_id=question_id, book=Path(book_path).name if book_path else "",
                   book_path=book_path, score=entry.get("score"), filter=verdict,
                   reason=entry.get("reason"), preview=str(entry.get("text") or "")[:200],
                   action=("loại đoạn" if verdict == HARD_FILTER else "giữ đoạn, ghi cảnh báo"))


SEARCH_CACHE_VERSION = 1
MAX_SEARCH_RESULTS = 50
MAX_QUERY_CHARS = 4000


@dataclass(frozen=True)
class SearchSlice:
    group_id: int
    kind: str
    questions: tuple[QuestionItem, ...]


def _bump(metrics: dict | None, key: str, amount: int = 1) -> None:
    if metrics is not None:
        metrics[key] = metrics.get(key, 0) + amount


def per_question_results(settings: Any, kind: str) -> int:
    return settings.file_search_results_short if kind == "short" else settings.file_search_results


def plan_search_slices(items: list[tuple[QuestionItem, int, str]],
                       settings: Any) -> list[SearchSlice]:
    """Gom câu cùng group_id và cùng loại, giữ thứ tự xuất hiện, chia lát theo cấu hình."""
    buckets: dict[tuple[int, str], list[QuestionItem]] = {}
    order: list[tuple[int, str]] = []
    for question, group_id, kind in items:
        if kind == "image":
            continue
        key = (int(group_id), kind)
        if key not in buckets:
            buckets[key] = []
            order.append(key)
        buckets[key].append(question)
    slices: list[SearchSlice] = []
    for group_id, kind in order:
        size = settings.long_search_group if kind == "long" else settings.short_search_group
        size = max(1, int(size))
        questions = buckets[(group_id, kind)]
        for start in range(0, len(questions), size):
            slices.append(SearchSlice(group_id, kind, tuple(questions[start:start + size])))
    return slices


def _question_query(question: QuestionItem) -> str:
    options = []
    for option in question.options:
        clean_option = re.sub(r"^\s*[A-D]\s*[.)]\s*", "", option, flags=re.I)
        if clean_option.strip().casefold().startswith(("đáp án trống", "đáp án trùng")):
            continue
        options.append(clean_option)
    return _normalized(" ".join([question.stem, *options]))


def _normalized_questions(questions: tuple[QuestionItem, ...]) -> list[dict[str, Any]]:
    return [{"stem": _normalized(question.stem),
             "options": [_normalized(option) for option in question.options]}
            for question in questions]


def _pool_size(slice_: SearchSlice, settings: Any) -> int:
    total = sum(per_question_results(settings, slice_.kind) for _ in slice_.questions)
    return max(1, min(MAX_SEARCH_RESULTS, total))


def _query_parts(slice_: SearchSlice) -> list[str]:
    return [f"[Câu {index}] {_question_query(question)}"
            for index, question in enumerate(slice_.questions, start=1)]


def _truncate_query(query: str) -> str:
    if len(query) <= MAX_QUERY_CHARS:
        return query
    cut = query[:MAX_QUERY_CHARS]
    return cut.rsplit(" || ", 1)[0] if " || " in cut else cut


# SDK 3.58.0 cho phép query là danh sách, nhưng VectorStoreSearchResponse
# không có chỉ số/ID query trong từng kết quả nên không ánh xạ được về từng câu.
def _combined_query(slice_: SearchSlice) -> str:
    return _truncate_query(" || ".join(_query_parts(slice_)))


def _books_identity(books: list[BookStore]) -> list[list[Any]]:
    rows = [[book.sha256, int(book.chunk), int(book.overlap)] for book in books]
    return sorted(rows, key=lambda row: (row[0], row[1], row[2]))


def _search_cache_dir() -> Path:
    return common.ROOT_DIR / ".cache" / "exam_gpt" / "search_pool"


def _slice_cache_path(slice_: SearchSlice, settings: Any, books: list[BookStore]) -> Path:
    identity = {"version": SEARCH_CACHE_VERSION, "retrieval": RETRIEVAL_VERSION,
                "content": _normalized_questions(slice_.questions), "kind": slice_.kind,
                "group_size": int(settings.long_search_group if slice_.kind == "long"
                                  else settings.short_search_group),
                "pool": _pool_size(slice_, settings), "max_results": MAX_SEARCH_RESULTS,
                "books": _books_identity(books)}
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True, ensure_ascii=False)
                            .encode("utf-8")).hexdigest()
    return _search_cache_dir() / f"{digest}.json"


def _single_cache_path(query: str, books: list[BookStore], top_k: int) -> Path:
    identity = {"version": SEARCH_CACHE_VERSION, "retrieval": RETRIEVAL_VERSION,
                "query": query, "top_k": top_k, "books": _books_identity(books)}
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True, ensure_ascii=False)
                            .encode("utf-8")).hexdigest()
    return _search_cache_dir() / f"{digest}.json"


def _cache_entry(row: dict[str, Any]) -> dict[str, Any] | None:
    if not isinstance(row.get("text"), str) or not row["text"].strip():
        return None
    verdict, reason = row.get("filter"), row.get("reason", "")
    if verdict not in {HARD_FILTER, SOFT_WARNING, None}:
        verdict, reason = classify_passage(row["text"])
    try:
        score = float(row.get("score", 0) or 0)
    except (TypeError, ValueError):
        return None
    return {"text": unicodedata.normalize("NFC", row["text"]), "score": score,
            "book_path": str(row.get("book_path") or ""),
            "book_sha256": str(row.get("book_sha256") or ""),
            "filter": verdict, "reason": reason}


def _read_cache(path: Path) -> list[dict[str, Any]] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return None
    if not isinstance(data, dict) or data.get("version") != SEARCH_CACHE_VERSION:
        return None
    rows = data.get("entries")
    if not isinstance(rows, list):
        return None
    entries = []
    for row in rows:
        entry = _cache_entry(row) if isinstance(row, dict) else None
        if entry is None:
            return None
        entries.append(entry)
    return entries


def _write_cache(path: Path, entries: list[dict[str, Any]], *, kind: str, pool: int,
                 question_ids: list[str], meta: dict[str, Any] | None = None) -> None:
    data = {"version": SEARCH_CACHE_VERSION, "retrieval": RETRIEVAL_VERSION,
            "kind": kind, "pool": pool, "questions": question_ids, "entries": entries}
    if meta:
        data.update({key: meta[key] for key in _BM25_META_KEYS if key in meta})
    write_json(path, data, reason="lưu kết quả truy xuất nhóm")


def _store_groups(books: list[BookStore]) -> dict[str, list[BookStore]]:
    groups: dict[str, list[BookStore]] = {}
    for book in books:
        groups.setdefault(str(book.vector_store_id), []).append(book)
    return groups


def _call_search(client: Any, store_id: str, query: str, max_results: int, *,
                 question_ids: list[str], file_key: str | None, metrics: dict | None,
                 max_retries: int) -> Any:
    from .solve import _is_retryable_error, _retry_delay

    requested_results = max(1, int(max_results))
    max_results = min(MAX_SEARCH_RESULTS, requested_results)
    _log_search_result_cap(requested_results, max_results, question_ids, file_key, metrics)

    for attempt in range(max_retries):
        _bump(metrics, "search_api_calls")
        try:
            return client.vector_stores.search(store_id, query=query,
                                               max_num_results=max_results, rewrite_query=False)
        except Exception as exc:
            message = redact(str(exc))
            if not _is_retryable_error(exc) or attempt + 1 >= max_retries:
                raise RuntimeError(
                    f"Lỗi truy xuất sách {type(exc).__name__}: {message}") from exc
            log_diagnostic(file_key, "retrieval", event="retry",
                           question_id=question_ids[0] if len(question_ids) == 1 else question_ids,
                           attempt=attempt + 1, error_class=type(exc).__name__, message=message)
            _bump(metrics, "retries")
            time.sleep(_retry_delay(attempt))
    raise RuntimeError("Không thể truy xuất sách.")


def _log_search_result_cap(requested: int, used: int, question_ids: list[str],
                           file_key: str | None, metrics: dict | None) -> None:
    if requested <= MAX_SEARCH_RESULTS or (metrics and metrics.get("_search_result_cap_logged")):
        return
    log_diagnostic(file_key, "retrieval", event="search_result_limit",
                   question_id=question_ids[0] if len(question_ids) == 1 else question_ids,
                   requested=requested, used=used,
                   action="giới hạn số kết quả theo trần API")
    if metrics is not None:
        metrics["_search_result_cap_logged"] = True


def _response_entries(response: Any, books: list[BookStore],
                      file_key: str | None = None) -> list[dict[str, Any]]:
    by_file = {str(book.file_id): book for book in books if book.file_id}
    by_name: dict[str, BookStore] = {}
    for book in books:
        by_name.setdefault(book.path.name, book)
    default = books[0] if books else None
    entries = []
    for item in _field(response, "data", []) or []:
        score = float(_field(item, "score", 0) or 0)
        file_id = str(_field(item, "file_id", "") or "")
        book = by_file.get(file_id) or by_name.get(str(_field(item, "filename", "") or ""))
        if book is None:
            book = default
            if file_key and default is not None:
                log_diagnostic(file_key, "retrieval", event="passage_book_unmapped",
                               vector_store_file_id=file_id, fallback_book=str(default.path))
        for content in _field(item, "content", []) or []:
            text = _field(content, "text", "")
            if not isinstance(text, str) or not text.strip():
                continue
            verdict, reason = classify_passage(text)
            entries.append({"text": unicodedata.normalize("NFC", text), "score": score,
                            "book_path": str(book.path) if book else "",
                            "book_sha256": book.sha256 if book else "",
                            "filter": verdict, "reason": reason})
    return entries


def _fetch_slice(client: Any, slice_: SearchSlice, books: list[BookStore], settings: Any, *,
                 metrics: dict | None, file_key: str | None, max_retries: int,
                 meta: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    pool = _pool_size(slice_, settings)
    requested_pool = sum(per_question_results(settings, slice_.kind) for _ in slice_.questions)
    _log_search_result_cap(requested_pool, pool,
                           [question.id for question in slice_.questions], file_key, metrics)
    full_query = " || ".join(_query_parts(slice_))
    query = _truncate_query(full_query)
    question_ids = [question.id for question in slice_.questions]
    merged: list[dict[str, Any]] = []
    seen: set[str] = set()
    raw_count = 0
    for store_id, store_books in _store_groups(books).items():
        response = _call_search(client, store_id, query, pool, question_ids=question_ids,
                                file_key=file_key, metrics=metrics, max_retries=max_retries)
        for entry in _response_entries(response, store_books, file_key):
            raw_count += 1
            key = _normalized(entry["text"]).casefold()
            if key in seen:
                continue
            seen.add(key)
            merged.append(entry)
    if meta is not None:
        meta.update({"query": query, "query_truncated": query != full_query,
                     "api_max_results": pool, "raw_result_count": raw_count})
    merged.sort(key=lambda entry: (-entry["score"], entry["text"]))
    _bump(metrics, "search_results", len(merged[:pool]))
    return merged[:pool]


def _entries_to_passages(entries: list[dict[str, Any]], books: list[BookStore],
                         questions: tuple[QuestionItem, ...], file_key: str | None) -> list[Passage]:
    by_sha = {book.sha256: book for book in books}
    question_ids = [question.id for question in questions]
    passages = []
    for entry in entries:
        raw_path = str(entry.get("book_path") or "")
        sha = str(entry.get("book_sha256") or "")
        book_path = raw_path
        existing_ok = bool(book_path) and Path(book_path).is_file()
        if existing_ok and sha:
            try:
                existing_ok = common.file_sha256(Path(book_path)) == sha
            except OSError:
                existing_ok = False
        if not existing_ok:
            missing_path = not book_path or not Path(book_path).is_file()
            resolved = resolve_book_path(raw_path, sha) if missing_path else None
            if resolved is not None:
                book_path = str(resolved)
            else:
                book = by_sha.get(sha)
                book_path = str(book.path) if book else book_path
                log_diagnostic(file_key, "retrieval", event="cached_book_missing",
                               book_path=raw_path, book_sha256=sha, selected_books=len(books),
                               action="dùng nội dung cache, cảnh báo thiếu sách gốc")
        _log_passage(file_key, question_ids, book_path, entry)
        if entry["filter"] == HARD_FILTER:
            continue
        passages.append(Passage(entry["text"], book_path, entry["score"]))
    return passages


_BM25_META_KEYS = ("query", "query_truncated", "api_max_results", "raw_result_count")


def _entries_digest(texts: list[str]) -> str:
    return hashlib.sha256(json.dumps(texts, ensure_ascii=False).encode("utf-8")).hexdigest()


def _bm25_valid(block: Any, digest: str, n_questions: int, n_entries: int) -> bool:
    """Chỉ dùng lại khối bm25 khi khớp phiên bản, digest và kích thước ma trận."""
    if not isinstance(block, dict):
        return False
    if block.get("version") != bm25.BM25_VERSION or block.get("tokenizer") != bm25.TOKENIZER_VERSION:
        return False
    if block.get("k1") != bm25.K1 or block.get("b") != bm25.B:
        return False
    if block.get("entries_digest") != digest:
        return False
    variants = block.get("variants")
    if not isinstance(variants, dict):
        return False
    for name in ("full", "stem", "fold"):
        variant = variants.get(name)
        if not isinstance(variant, dict):
            return False
        for key in ("scores", "shared"):
            matrix = variant.get(key)
            if not isinstance(matrix, list) or len(matrix) != n_questions:
                return False
            if any(not isinstance(row, list) or len(row) != n_entries for row in matrix):
                return False
    return True


def _variant(texts: list[str], documents: list[list[str]], index: bm25.Bm25Index,
             *, bigrams: bool) -> dict[str, list[list[Any]]]:
    queries = [bm25.tokenize(text, bigrams=bigrams) for text in texts]
    scores, shared = bm25.score_matrix(queries, documents, index)
    return {"scores": scores, "shared": shared}


def _bm25_block(slice_: SearchSlice, entries: list[dict[str, Any]], texts: list[str],
                books: list[BookStore], digest: str) -> dict[str, Any]:
    """Điểm BM25 theo vị trí câu trong lát và theo đúng thứ tự entries (kể cả HARD_FILTER)."""
    full_texts = [_question_query(question) for question in slice_.questions]
    stem_texts = [_normalized(question.stem) for question in slice_.questions]
    try:
        index, folded_index = bm25.book_indexes(books)
        idf_source = "books"
    except Exception:
        pool_texts = [str(entry.get("text") or "") for entry in entries
                      if entry.get("filter") != HARD_FILTER] or list(texts)
        index = bm25.pool_index(pool_texts)
        folded_index = bm25.pool_index(pool_texts, folded=True)
        idf_source = "pool"
    documents = [bm25.tokenize(text) for text in texts]
    folded = [bm25.tokenize(bm25.fold(text), bigrams=False) for text in texts]
    variants = {"full": _variant(full_texts, documents, index, bigrams=True),
                "stem": _variant(stem_texts, documents, index, bigrams=True),
                "fold": _variant([bm25.fold(text) for text in full_texts], folded,
                                 folded_index, bigrams=False)}
    return {"version": bm25.BM25_VERSION, "tokenizer": bm25.TOKENIZER_VERSION,
            "k1": bm25.K1, "b": bm25.B, "idf_source": idf_source,
            "entries_digest": digest, "variants": variants}


def _log_bm25_scored(file_key: str | None, slice_: SearchSlice,
                     block: dict[str, Any]) -> None:
    full = block["variants"]["full"]
    per_question = []
    for scores, shared in zip(full["scores"], full["shared"]):
        best = max(range(len(scores)), key=lambda index: (scores[index], -index)) if scores else None
        per_question.append({"best_full_rank": best + 1 if best is not None else None,
                             "zero_shared": not any(shared)})
    log_diagnostic(file_key, "retrieval", event="bm25_scored",
                   slice_questions=[question.id for question in slice_.questions],
                   idf_source=block["idf_source"], per_question=per_question,
                   action="ghi điểm BM25 vào cache, không đổi danh sách đoạn trả về")


def _ensure_bm25(cache_path: Path, slice_: SearchSlice, books: list[BookStore],
                 file_key: str | None, metrics: dict | None) -> None:
    """Bổ sung khóa bm25 vào file cache lát; lỗi chỉ ghi chẩn đoán rồi bỏ qua."""
    try:
        data = json.loads(cache_path.read_text(encoding="utf-8"))
        entries = data.get("entries") if isinstance(data, dict) else None
        if not isinstance(entries, list) or len(entries) < len(slice_.questions):
            raise ValueError("cache lát không hợp lệ để chấm BM25")
        texts = [str(entry.get("text") or "") for entry in entries]
        digest = _entries_digest(texts)
        if _bm25_valid(data.get("bm25"), digest, len(slice_.questions), len(entries)):
            _bump(metrics, "bm25_cache_hits")
            return
        block = _bm25_block(slice_, entries, texts, books, digest)
        data["bm25"] = block
        write_json(cache_path, data, reason="lưu điểm BM25 cho lát truy xuất")
        _bump(metrics, "bm25_scored_slices")
        _log_bm25_scored(file_key, slice_, block)
    except Exception as exc:
        log_diagnostic(file_key, "retrieval", event="bm25_failed", severity="WARNING",
                       slice_questions=[question.id for question in slice_.questions],
                       error_class=type(exc).__name__, message=str(exc)[:500],
                       action="bỏ qua BM25, giữ nguyên kết quả truy xuất")


def search_grouped_questions(client: Any, items: list[tuple[QuestionItem, int, str]],
                             books: list[BookStore], settings: Any, *,
                             force: bool = False, force_ids: set[str] | None = None,
                             metrics: dict | None = None, file_key: str | None = None,
                             max_retries: int = 3) -> dict[str, list[Passage]]:
    """Truy xuất theo nhóm; trả đoạn sách cho từng question_id."""
    result: dict[str, list[Passage]] = {}
    if not items or not books:
        return result
    slices = plan_search_slices(items, settings)
    seen: dict[str, list[dict[str, Any]]] = {}
    for slice_ in slices:
        _bump(metrics, "search_groups")
        forced = bool(force) if force_ids is None else bool(force and force_ids) and all(
            question.id in force_ids for question in slice_.questions)
        cache_path = _slice_cache_path(slice_, settings, books)
        cache_key = str(cache_path)
        if cache_key in seen:
            _bump(metrics, "deduped_queries")
            entries = seen[cache_key]
        else:
            meta: dict[str, Any] = {}
            entries = None if forced else _read_cache(cache_path)
            if entries is not None:
                _bump(metrics, "cache_hits")
            else:
                _bump(metrics, "cache_misses")
                entries = _fetch_slice(client, slice_, books, settings, metrics=metrics,
                                       file_key=file_key, max_retries=max_retries, meta=meta)
                if len(entries) < len(slice_.questions):
                    reason = ("không có kết quả" if not entries else
                              f"chỉ {len(entries)} kết quả cho {len(slice_.questions)} câu")
                    log_diagnostic(file_key, "retrieval", event="search_group_fallback",
                                   question_id=[question.id for question in slice_.questions],
                                   group_id=slice_.group_id, kind=slice_.kind,
                                   result_count=len(entries), reason=reason,
                                   action="truy xuất riêng từng câu cho lát này")
                    _bump(metrics, "fallback_to_single")
                    for question in slice_.questions:
                        result[question.id] = search_question(
                            client, question, books,
                            per_question_results(settings, slice_.kind), force=forced,
                            metrics=metrics, file_key=file_key, max_retries=max_retries)
                    continue
                _write_cache(cache_path, entries, kind=slice_.kind,
                             pool=_pool_size(slice_, settings),
                             question_ids=[question.id for question in slice_.questions],
                             meta=meta)
            _ensure_bm25(cache_path, slice_, books, file_key, metrics)
            seen[cache_key] = entries
        passages = _entries_to_passages(entries, books, slice_.questions, file_key)
        for question in slice_.questions:
            result[question.id] = passages
    return result


def search_question(client: Any, question: QuestionItem, books: list[BookStore], top_k: int,
                    *, force: bool = False, metrics: dict | None = None,
                    file_key: str | None = None, max_retries: int = 3) -> list[Passage]:
    query = _question_query(question)
    passages: list[Passage] = []
    for store_id, store_books in _store_groups(books).items():
        path = _single_cache_path(query, store_books, top_k)
        entries = None if force else _read_cache(path)
        if entries is None:
            _bump(metrics, "cache_misses")
            response = _call_search(client, store_id, query, top_k * 2,
                                    question_ids=[question.id], file_key=file_key,
                                    metrics=metrics, max_retries=max_retries)
            entries = _response_entries(response, store_books, file_key)
            _bump(metrics, "search_results", len(entries))
            _write_cache(path, entries, kind="short", pool=top_k, question_ids=[question.id])
        else:
            _bump(metrics, "cache_hits")
        kept = _entries_to_passages(entries, store_books, (question,), file_key)
        passages.extend(kept[:top_k])
    return passages


def cached_passages_by_text() -> dict[str, list[Passage]]:
    """Đọc cache truy xuất cũ/mới để khôi phục Passage cho batch cũ thiếu metadata."""
    base = common.ROOT_DIR / ".cache" / "exam_gpt"
    result: dict[str, list[Passage]] = {}
    for name in ("search", "search_pool"):
        folder = base / name
        if not folder.is_dir():
            continue
        for path in sorted(folder.glob("*.json")):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError, TypeError):
                continue
            rows = data.get("entries") if isinstance(data, dict) else data
            if not isinstance(rows, list):
                continue
            for row in rows:
                if not isinstance(row, dict) or not isinstance(row.get("text"), str):
                    continue
                text = unicodedata.normalize("NFC", row["text"])
                key = _normalized(text)
                passage = Passage(text, str(row.get("book_path") or ""),
                                  float(row.get("score", 0) or 0))
                bucket = result.setdefault(key, [])
                if all((p.book_path, p.text) != (passage.book_path, passage.text) for p in bucket):
                    bucket.append(passage)
    return result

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
