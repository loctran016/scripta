"""Dựng yêu cầu Responses có cấu trúc và giải đồng bộ."""

import hashlib
import json
import re
import time
import unicodedata
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from openai import (APIConnectionError, APITimeoutError, AuthenticationError, BadRequestError,
                    NotFoundError, PermissionDeniedError, RateLimitError)
from src.core import common
from src.core.prompts import render_prompt
from src.llm.exam_logging import log_print as print
from . import retrieval
from .books import BookStore, _field
from .config import Settings
from .events import log_diagnostic, log_event, redact
from .preprocess import MATH_INTENT_RE, QuestionItem
from .retrieval import Passage, heading_for_quote, verify_quote
from .storage import write_json

PROMPT_VERSION = "exam-gpt-solver-v1"
_NULL_STRING = {"type": ["string", "null"]}
SCHEMA = {"type": "object", "additionalProperties": False, "required": ["results"],
          "properties": {"results": {"type": "array", "items": {
              "type": "object", "additionalProperties": False,
              "required": ["id", "answer", "explanation", "hint", "formula_work", "source_ids", "quote", "grounded"],
              "properties": {"id": {"type": "string"},
                             "answer": {"type": "string", "enum": ["A", "B", "C", "D"]},
                             "explanation": {"type": "string"}, "hint": _NULL_STRING,
                             "formula_work": _NULL_STRING, "source_ids": {"type": "array", "items": {"type": "string"}},
                             "quote": _NULL_STRING, "grounded": {"type": "boolean"}}}}}}


@dataclass
class PreparedQuestion:
    question: QuestionItem
    group_id: int
    kind: str
    passages: list[Passage]


@dataclass
class SolveRequest:
    questions: list[PreparedQuestion]
    body: dict[str, Any]
    sources: dict[str, Passage]
    allowed: dict[str, set[str]]


# Mã lỗi dùng cho chẩn đoán; không thêm trường vào schema JSON xuất ra.
REQUEST_RESPONSE_INCOMPLETE = "REQUEST_RESPONSE_INCOMPLETE"
REQUEST_RESPONSE_NOT_COMPLETED = "REQUEST_RESPONSE_NOT_COMPLETED"
REQUEST_JSON_INVALID = "REQUEST_JSON_INVALID"
REQUEST_RESULTS_INVALID = "REQUEST_RESULTS_INVALID"
QUESTION_MISSING = "QUESTION_MISSING"
QUESTION_DUPLICATE = "QUESTION_DUPLICATE"
QUESTION_SCHEMA_INVALID = "QUESTION_SCHEMA_INVALID"
QUESTION_ANSWER_LABEL_INVALID = "QUESTION_ANSWER_LABEL_INVALID"
ANSWER_LABEL_REMAPPED = "ANSWER_LABEL_REMAPPED"
FIELD_SOURCE_NOT_ALLOWED = "FIELD_SOURCE_NOT_ALLOWED"
FIELD_QUOTE_UNVERIFIED = "FIELD_QUOTE_UNVERIFIED"
FIELD_FORMULA_MODE_MISMATCH = "FIELD_FORMULA_MODE_MISMATCH"
QUESTION_INPUT_INCOMPLETE = "QUESTION_INPUT_INCOMPLETE"
FIELD_ANSWER_NULL = "FIELD_ANSWER_NULL"
ANSWER_UNCERTAIN = "ANSWER_UNCERTAIN"
ANSWER_UNCERTAIN_NOTE = "Đáp án không chắc, vui lòng kiểm tra lại"


@dataclass
class ParseOutcome:
    """Kết quả đọc một response: giữ câu hợp lệ, tách lỗi câu khỏi lỗi request."""
    results: dict[str, dict[str, Any]]
    question_errors: dict[str, dict[str, Any]]
    warnings: dict[str, list[str]]
    request_error: dict[str, Any] | None = None
    salvaged: int = 0


def _labels(q: QuestionItem) -> set[str]:
    labels = set()
    for option in q.options:
        match = _OPTION_PREFIX_RE.match(_option_text(option))
        if match is None or not match.group(2).strip() or _placeholder_kind(option) is not None:
            continue
        labels.add(match.group(1).upper())
    return labels


_OPTION_PREFIX_RE = re.compile(r"^\s*([A-D])\s*[.)]\s*(.*)$", re.I)
_EMPTY_OPTION_RE = re.compile(r"^đáp án trống\s*[.)]?\s*(?:\([^)]*\))?\s*$", re.I)
_DUPLICATE_OPTION_RE = re.compile(
    r"^(?:đáp án trùng với|đáp án trùng|trùng với|trùng đáp án)\s+"
    r"(?:(?:đáp án|phương án|lựa chọn)\s+)?([A-D])\s*[.)]?\s*(?:\([^)]*\))?\s*$",
    re.I)


def _option_text(option: str) -> str:
    """Chuẩn hoá để SO KHỚP: NFC và thay NBSP; không đổi q.options."""
    return unicodedata.normalize("NFC", option).replace("\u00a0", " ")


def _placeholder_kind(option: str) -> tuple[str, str | None] | None:
    """Nhận lựa chọn giữ chỗ khi TOÀN BỘ phần sau nhãn là "đáp án trống"
    hoặc "…trùng… X" (không phải chỉ là tiền tố)."""
    match = _OPTION_PREFIX_RE.match(_option_text(option))
    if match is None:
        return None
    text = match.group(2).strip()
    if _EMPTY_OPTION_RE.match(text):
        return ("empty", None)
    duplicate = _DUPLICATE_OPTION_RE.match(text)
    if duplicate is not None:
        return ("duplicate", duplicate.group(1).upper())
    return None


def _leading_label(value: Any) -> str | None:
    """Nhãn A-D ở đầu chuỗi ("A", "A.", "A) ..."), chưa kiểm tra có trong câu."""
    if not isinstance(value, str):
        return None
    match = re.match(r"^\s*([A-D])(?=\s|[.)]|$)", value, re.I)
    return match.group(1).upper() if match else None


def _normalize_label(value: Any, labels: set[str]) -> str | None:
    """Nhận "A", "A.", "A) ...", "A. nội dung" và trả về nhãn A-D có trong câu."""
    label = _leading_label(value)
    return label if label in labels else None


def _duplicate_answer(q: QuestionItem, label: str | None) -> str | None:
    """Lựa chọn `label` là bản "trùng …" của X; trả X nếu X còn hợp lệ."""
    if label is None:
        return None
    labels = _labels(q)
    for option in q.options:
        match = _OPTION_PREFIX_RE.match(_option_text(option))
        if match is None or match.group(1).upper() != label:
            continue
        kind = _placeholder_kind(option)
        if (kind is not None and kind[0] == "duplicate"
                and kind[1] in labels and kind[1] != label):
            return kind[1]
    return None


def _with_final_note(text: str, note: str) -> str:
    """Đặt câu ghi chú đúng một lần ở cuối explanation."""
    if note not in text:
        return f"{text.rstrip()} {note}".strip()
    rest = " ".join(part.strip() for part in text.split(note) if part.strip())
    return f"{rest} {note}".strip()

def make_requests(items: list[PreparedQuestion], settings: Settings, formula_mode: str) -> list[SolveRequest]:
    groups: dict[tuple[int, str], list[PreparedQuestion]] = defaultdict(list)
    for item in items:
        if item.kind != "image":
            groups[(item.group_id, item.kind)].append(item)
    requests = []
    for (group, kind), group_items in sorted(groups.items()):
        limit = settings.long_per_request if kind == "long" else settings.short_per_request
        for start in range(0, len(group_items), limit):
            chunk = group_items[start:start + limit]
            sources: dict[str, Passage] = {}
            by_content: dict[tuple[str, str], str] = {}
            allowed: dict[str, set[str]] = {}
            questions = []
            for item in chunk:
                source_ids = []
                for passage in item.passages:
                    identity = (passage.book_path, passage.text)
                    if identity not in by_content:
                        sid = f"S{len(sources) + 1}"
                        by_content[identity] = sid
                        sources[sid] = passage
                    source_ids.append(by_content[identity])
                allowed[item.question.id] = set(source_ids)
                questions.append({"id": item.question.id, "stem": item.question.stem,
                                  "options": item.question.options, "source_ids": source_ids})
            payload = {"questions": questions, "sources": [{"id": sid, "text": p.text} for sid, p in sources.items()]}
            body = {"model": settings.model,
                    "reasoning": {"effort": settings.reasoning_long if kind == "long" else settings.reasoning_short},
                    "input": [{"role": "developer", "content": [{"type": "input_text", "text": render_prompt("exam_gpt_solver", formula_mode=formula_mode, max_sources=retrieval.per_question_results(settings, kind))}]},
                              {"role": "user", "content": [{"type": "input_text", "text": json.dumps(payload, ensure_ascii=False)}]}],
                    "text": {"format": {"type": "json_schema", "name": "exam_results", "strict": True, "schema": SCHEMA}},
                    "max_output_tokens": len(chunk) * (
                        settings.long_out_tokens_per_q if kind == "long" else settings.out_tokens_per_q
                    ) + (settings.reasoning_reserve_long if kind == "long"
                         else settings.reasoning_reserve_short)}
            requests.append(SolveRequest(chunk, body, sources, allowed))
    return requests


def _response_text(response: Any) -> str:
    text = _field(response, "output_text", "")
    if text:
        return text
    chunks = []
    for item in _field(response, "output", []) or []:
        for content in _field(item, "content", []) or []:
            if _field(content, "type") == "output_text":
                chunks.append(_field(content, "text", ""))
    return "".join(chunks)


def _question_error(code: str, reason: str, raw: Any = None) -> dict[str, Any]:
    return {"code": code, "reason": reason, "raw": raw}


def error_result(item: PreparedQuestion, message: str) -> dict[str, Any]:
    """Dòng kết quả lỗi giữ đủ trường của schema xuất ra.

    Ưu tiên vẫn có đáp án: nếu câu có khóa cũ hợp lệ trong PDF thì dùng khóa đó,
    giữ status="error" để --retry-failed vẫn nhặt lại và kết quả không bị cache.
    """
    q = item.question
    labels = _labels(q)
    answer = _normalize_label(q.raw_key, labels)
    if answer is None:
        answer = _duplicate_answer(q, _leading_label(q.raw_key))
    explanation = message
    if answer is not None:
        explanation = (f"{message} Đáp án lấy từ khóa cũ trong PDF, AI chưa giải được. "
                       f"{ANSWER_UNCERTAIN_NOTE}")
    return {"group_id": item.group_id, "answer": answer, "status": "error", "hint": None,
            "formula_work": None, "explanation": explanation,
            "textbook_excerpt": None, "note_ref": "Không có trích dẫn từ sách"}


def _formula_normalized(value: Any) -> str:
    if value is None:
        return ""
    return re.sub(r"\s+", " ", str(value)).strip().rstrip(".").casefold()


def _formula_expected(formula_mode: str, has_math: bool) -> str | None:
    """None = phải để trống; "không có phép tính" = đúng câu chữ; "" = phải có lời giải."""
    if formula_mode == "off" or (formula_mode == "calc_only" and not has_math):
        return None
    if not has_math:
        return "không có phép tính"
    return ""


def _formula_mismatch_reason(formula: Any, expected: str | None) -> str | None:
    actual = _formula_normalized(formula)
    if expected is None:
        return None if not actual else f"chế độ không cần phép tính nhưng model trả {formula!r}"
    if expected == "không có phép tính":
        return None if actual == expected else f"câu không có phép tính nhưng formula_work={formula!r}"
    return None if actual else "câu cần tính toán nhưng formula_work trống"


def _validate_row(item: PreparedQuestion, row: dict[str, Any], request: SolveRequest,
                  formula_mode: str, required: set[str]) -> tuple[dict[str, Any] | None, list[str], dict[str, Any] | None]:
    """Kiểm một câu duy nhất; trả (kết quả, cảnh báo, lỗi câu) và không ném lỗi."""
    q = item.question
    if set(row) != required or not isinstance(row.get("explanation"), str):
        return None, [], _question_error(QUESTION_SCHEMA_INVALID, "Kết quả sai schema", row)
    if any(row[name] is not None and not isinstance(row[name], str)
           for name in ("answer", "hint", "formula_work", "quote")):
        return None, [], _question_error(QUESTION_SCHEMA_INVALID, "Kiểu trường kết quả không hợp lệ", row)
    source_ids = row["source_ids"]
    if (not isinstance(source_ids, list) or not all(isinstance(s, str) for s in source_ids)
            or type(row["grounded"]) is not bool):
        return None, [], _question_error(QUESTION_SCHEMA_INVALID, "Nguồn không hợp lệ", row)
    labels = _labels(q)
    if len(labels) < 2:
        return None, [], _question_error(
            QUESTION_INPUT_INCOMPLETE,
            "Câu có dưới hai phương án hợp lệ; cần sửa câu hỏi trước khi giải", row)
    raw_answer = row["answer"]
    answer = None if raw_answer is None else _normalize_label(raw_answer, labels)
    remapped_from = None
    if raw_answer is not None and answer is None:
        leading = _leading_label(raw_answer)
        target = _duplicate_answer(q, leading)
        if target is not None:
            answer, remapped_from = target, leading
    if raw_answer is not None and answer is None:
        return None, [], _question_error(QUESTION_ANSWER_LABEL_INVALID, "Nhãn đáp án không hợp lệ", row)
    warnings: list[str] = []
    if remapped_from is not None:
        warnings.append(f"{ANSWER_LABEL_REMAPPED}: lựa chọn {remapped_from} là đáp án trùng; "
                        f"dùng đáp án {answer}")
    explanation = row["explanation"]
    model_uncertain = ANSWER_UNCERTAIN_NOTE in explanation
    if row["grounded"] is False:
        explanation = _with_final_note(explanation, ANSWER_UNCERTAIN_NOTE)
    if model_uncertain:
        explanation = _with_final_note(explanation, ANSWER_UNCERTAIN_NOTE)
    if row["grounded"] is False or model_uncertain:
        reason = "câu không đủ căn cứ" if row["grounded"] is False else "model ghi không chắc chắn"
        warnings.append(f"{ANSWER_UNCERTAIN}: {reason}; cần người soát lại")
    has_math = bool(MATH_INTENT_RE.search(" ".join([q.stem, *q.options])))
    formula = row["formula_work"]
    mismatch = _formula_mismatch_reason(formula, _formula_expected(formula_mode, has_math))
    if mismatch:
        warnings.append(f"{FIELD_FORMULA_MODE_MISMATCH}: {mismatch}")
    allowed = request.allowed.get(q.id, set())
    invalid_sources = [sid for sid in source_ids if sid not in allowed]
    if invalid_sources:
        warnings.append(f"{FIELD_SOURCE_NOT_ALLOWED}: model trích {invalid_sources}; "
                        f"nguồn hợp lệ của câu: {sorted(allowed)}")
        quote, note_ref = None, "Nguồn không thuộc câu"
    else:
        quote, note_ref = verify_quote(row["quote"], source_ids, request.sources, allowed, row["grounded"])
        if row["quote"] and quote is None:
            warnings.append(f"{FIELD_QUOTE_UNVERIFIED}: {note_ref}")
    if answer is None:
        warnings.append(f"{FIELD_ANSWER_NULL}: model trả answer=null")
    status = "error" if answer is None else ("verified" if q.raw_key and answer == q.raw_key
                                             else "conflict" if q.raw_key else "ai_only")
    result = {"group_id": item.group_id, "answer": answer, "status": status,
              "hint": row["hint"], "formula_work": formula,
              "explanation": explanation if answer else explanation or "Không xác định được đáp án.",
              "textbook_excerpt": quote, "note_ref": note_ref}
    return result, warnings, None


_DECODER = json.JSONDecoder()


def _salvage_rows(text: Any) -> list[dict[str, Any]]:
    """Vớt các object đã hoàn chỉnh từ JSON bị cắt cụt (status incomplete)."""
    if not isinstance(text, str):
        return []
    match = re.search(r'"results"\s*:\s*\[', text)
    if match is None:
        return []
    index, rows = match.end(), []
    while True:
        while index < len(text) and text[index] in " \t\r\n,":
            index += 1
        if index >= len(text) or text[index] == "]":
            break
        try:
            row, index = _DECODER.raw_decode(text, index)
        except ValueError:
            break
        if isinstance(row, dict):
            rows.append(row)
    return rows


def parse_response(request: SolveRequest, response: Any, formula_mode: str) -> ParseOutcome:
    """Đọc response; chỉ trả lỗi cấp request khi không thể xác định từng câu."""
    status = _field(response, "status")
    raw_text = _response_text(response)
    salvaged = 0
    if status == "incomplete":
        rows = _salvage_rows(raw_text)
        if not rows:
            details = _field(response, "incomplete_details", None)
            return ParseOutcome({}, {}, {}, _question_error(
                REQUEST_RESPONSE_INCOMPLETE,
                f"Phản hồi chưa hoàn tất (incomplete_details={details!r}, response_id={_field(response, 'id')!r})",
                raw_text))
        salvaged = len(rows)
    else:
        if status != "completed":
            return ParseOutcome({}, {}, {}, _question_error(
                REQUEST_RESPONSE_NOT_COMPLETED, f"Phản hồi có status={status!r}", raw_text))
        try:
            data = json.loads(raw_text)
        except (ValueError, TypeError):
            return ParseOutcome({}, {}, {}, _question_error(
                REQUEST_JSON_INVALID, "JSON phản hồi không hợp lệ", raw_text))
        rows = data.get("results") if isinstance(data, dict) else None
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        return ParseOutcome({}, {}, {}, _question_error(
            REQUEST_RESULTS_INVALID, "Thiếu danh sách kết quả", raw_text))
    required = set(SCHEMA["properties"]["results"]["items"]["required"])
    expected = {item.question.id for item in request.questions}
    by_id: dict[str, list[dict[str, Any]]] = defaultdict(list)
    warnings: dict[str, list[str]] = {}
    for row in rows:
        row_id = row.get("id")
        if not isinstance(row_id, str):
            warnings.setdefault("<không có ID>", []).append(f"Kết quả thiếu id hợp lệ: {row_id!r}")
            continue
        if row_id not in expected:
            warnings.setdefault("<ID lạ>", []).append(f"ID ngoài yêu cầu: {row_id!r}")
        by_id[row_id].append(row)
    results: dict[str, dict[str, Any]] = {}
    errors: dict[str, dict[str, Any]] = {}
    for item in request.questions:
        qid = item.question.id
        matched = by_id.get(qid, [])
        if not matched:
            errors[qid] = _question_error(QUESTION_MISSING, "Thiếu kết quả cho câu này")
            continue
        if len(matched) > 1:
            errors[qid] = _question_error(QUESTION_DUPLICATE, "Có nhiều kết quả cùng ID", matched)
            continue
        result, messages, error = _validate_row(item, matched[0], request, formula_mode, required)
        if error is not None:
            errors[qid] = error
            continue
        if messages:
            warnings[qid] = messages
        results[qid] = result
    return ParseOutcome(results, errors, warnings, salvaged=salvaged)


def result_cache_path(item: PreparedQuestion, books: list[BookStore], settings: Settings, formula_mode: str) -> Path:
    q = item.question
    identity = {"stem": unicodedata.normalize("NFC", q.stem), "options": [unicodedata.normalize("NFC", x) for x in q.options],
                "group": item.group_id, "books": [(b.sha256, b.chunk, b.overlap) for b in books],
                "top_k": settings.file_search_results, "model": settings.model,
                "retrieval_settings": {
                    "file_search_results_short": settings.file_search_results_short,
                    "short_search_group": settings.short_search_group,
                    "long_search_group": settings.long_search_group,
                    "max_search_results": retrieval.MAX_SEARCH_RESULTS,
                    "max_query_chars": retrieval.MAX_QUERY_CHARS,
                },
                "effort": settings.reasoning_long if item.kind == "long" else settings.reasoning_short,
                "prompt": PROMPT_VERSION, "retrieval": retrieval.RETRIEVAL_VERSION,
                "formula": formula_mode}
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
    return common.ROOT_DIR / ".cache" / "exam_gpt" / "results" / f"{digest}.json"


def load_result(item: PreparedQuestion, books: list[BookStore], settings: Settings, formula_mode: str) -> dict | None:
    try:
        data = json.loads(result_cache_path(item, books, settings, formula_mode).read_text(encoding="utf-8"))
        required = {"group_id", "answer", "status", "hint", "formula_work", "explanation", "textbook_excerpt", "note_ref"}
        if not isinstance(data, dict) or not required.issubset(data) or data.get("answer") not in _labels(item.question):
            return None
        data["group_id"] = item.group_id
        answer, key = data["answer"], item.question.raw_key
        data["status"] = "verified" if key and answer == key else "conflict" if key else "ai_only"
        if data["textbook_excerpt"]:
            data["note_ref"] = next((heading for book in books
                                     if (heading := heading_for_quote(book.path, data["textbook_excerpt"]))), None)
            if data["note_ref"] is None:
                return None
        return data
    except (OSError, ValueError, KeyError, TypeError):
        return None


_RETRY_BASE_SECONDS = 2.0


def _retry_delay(attempt: int) -> float:
    return min(_RETRY_BASE_SECONDS * (2 ** attempt), 30.0)


def _is_quota_error(exc: Exception) -> bool:
    return getattr(exc, "code", None) == "insufficient_quota" or "insufficient_quota" in str(exc).casefold()


def _is_retryable_error(exc: Exception) -> bool:
    """Chỉ thử lại lỗi tạm thời: timeout, mất kết nối, 429 rate limit, 5xx."""
    if isinstance(exc, (BadRequestError, AuthenticationError, PermissionDeniedError, NotFoundError)):
        return False
    if _is_quota_error(exc):
        return False
    if isinstance(exc, (APIConnectionError, APITimeoutError, RateLimitError)):
        return True
    status_code = getattr(exc, "status_code", None)
    return isinstance(status_code, int) and (status_code == 429 or status_code >= 500)


def add_usage(metrics: dict | None, usage: Any, mode: str) -> None:
    if metrics is None:
        return
    input_tokens = int(_field(usage, "input_tokens", 0) or 0)
    output_tokens = int(_field(usage, "output_tokens", 0) or 0)
    metrics["input_tokens"] = metrics.get("input_tokens", 0) + input_tokens
    metrics["output_tokens"] = metrics.get("output_tokens", 0) + output_tokens
    metrics[f"{mode}_input_tokens"] = metrics.get(f"{mode}_input_tokens", 0) + input_tokens
    metrics[f"{mode}_output_tokens"] = metrics.get(f"{mode}_output_tokens", 0) + output_tokens


def solve_sync(client: Any, requests: list[SolveRequest], settings: Settings, formula_mode: str,
               books: list[BookStore], *, metrics: dict | None = None,
               file_key: str | None = None) -> dict[str, dict[str, Any]]:
    results: dict[str, dict[str, Any]] = {}
    stop_message: str | None = None
    for request_index, request in enumerate(requests):
        outcome: ParseOutcome | None = None
        failure = ""
        for attempt in range(settings.max_retries):
            started = time.monotonic()
            try:
                response = client.responses.create(**request.body)
            except Exception as exc:
                redacted = redact(str(exc))
                if not _is_retryable_error(exc):
                    if file_key:
                        log_event(file_key, "solve", "error", duration=time.monotonic() - started,
                                  model=settings.model, error_class=type(exc).__name__, message=redacted)
                    if file_key:
                        log_diagnostic(file_key, "solve", event="api_error", attempt=attempt + 1,
                                      max_attempts=settings.max_retries, error_class=type(exc).__name__,
                                      message=redacted, action="dừng các request còn lại, không thử lại")
                    _bump(metrics, "request_errors")
                    if _is_quota_error(exc):
                        failure = f"Hết hạn mức OpenAI (insufficient_quota); không thử lại: {redacted}"
                    else:
                        failure = f"Lỗi OpenAI không thể thử lại: {type(exc).__name__}: {redacted}"
                    if metrics is not None:
                        metrics["fatal_api_errors"] = metrics.get("fatal_api_errors", 0) + 1
                        metrics["fatal_api_error_message"] = failure
                    stop_message = failure
                    break
                if attempt + 1 >= settings.max_retries:
                    failure = f"Lỗi tạm thời sau {settings.max_retries} lần thử: {type(exc).__name__}: {redacted}"
                    if file_key:
                        log_event(file_key, "solve", "error", duration=time.monotonic() - started,
                                  model=settings.model, error_class=type(exc).__name__, message=redacted)
                    if file_key:
                        log_diagnostic(file_key, "solve", event="retry_exhausted", attempt=attempt + 1,
                                      max_attempts=settings.max_retries, error_class=type(exc).__name__,
                                      message=redacted, action="dừng sau số lần thử tối đa")
                    _bump(metrics, "request_errors")
                    break
                delay = _retry_delay(attempt)
                if file_key:
                    log_event(file_key, "solve", "retry", duration=time.monotonic() - started,
                              model=settings.model, error_class=type(exc).__name__,
                              message=f"thử lại sau {delay:.1f}s: {redacted}")
                if file_key:
                    log_diagnostic(file_key, "solve", event="retry", attempt=attempt + 1,
                                  max_attempts=settings.max_retries, error_class=type(exc).__name__,
                                  message=redacted, delay_seconds=delay, action="thử lại")
                _bump(metrics, "retries")
                time.sleep(delay)
                continue
            usage = _field(response, "usage", {}) or {}
            add_usage(metrics, usage, "sync")
            outcome = parse_response(request, response, formula_mode)
            _log_solve_outcome(file_key, request, outcome, settings)
            _bump(metrics, "warning_questions", len(outcome.warnings))
            _bump(metrics, "question_errors", len(outcome.question_errors))
            if outcome.request_error is not None:
                _bump(metrics, "request_errors")
            if outcome.request_error is not None:
                failure = str(outcome.request_error["reason"])
                if file_key:
                    log_event(file_key, "solve", "error", duration=time.monotonic() - started,
                              model=settings.model, reasoning=request.body["reasoning"]["effort"],
                              response_id=_field(response, "id"),
                              error_class=outcome.request_error["code"], message=failure)
                break
            if file_key:
                log_event(file_key, "solve", "ok", duration=time.monotonic() - started,
                          model=settings.model, reasoning=request.body["reasoning"]["effort"],
                          response_id=_field(response, "id"), counts={"questions": len(request.questions)},
                          tokens={"input": _field(usage, "input_tokens", 0), "output": _field(usage, "output_tokens", 0)})
                for qid, messages in outcome.warnings.items():
                    for text in messages:
                        log_event(file_key, "solve", "skip", error_class=text.split(":", 1)[0],
                                  message=f"{qid}: {text}")
                for qid, error in outcome.question_errors.items():
                    log_event(file_key, "solve", "error", error_class=error["code"],
                              message=f"{qid}: {error['reason']}")
            break
        if outcome is not None and outcome.request_error is None:
            result = dict(outcome.results)
            by_id = {item.question.id: item for item in request.questions}
            for qid, error in outcome.question_errors.items():
                result[qid] = error_result(by_id[qid], error["reason"])
        else:
            message = failure or (outcome.request_error["reason"] if outcome else "")
            result = {item.question.id: error_result(item, message or "Không nhận được kết quả hợp lệ.")
                      for item in request.questions}
        for item in request.questions:
            row = result[item.question.id]
            if row["status"] != "error":
                write_json(result_cache_path(item, books, settings, formula_mode), row,
                           reason="lưu kết quả giải câu hỏi")
        results.update(result)
        if stop_message is not None:
            remaining = requests[request_index + 1:]
            for pending in remaining:
                message = f"Không gửi request do request trước dừng: {stop_message}"
                for item in pending.questions:
                    results[item.question.id] = error_result(item, message)
                _bump(metrics, "request_errors")
                if file_key:
                    log_diagnostic(file_key, "solve", event="request_not_sent",
                                  question_ids=[item.question.id for item in pending.questions],
                                  code="REQUEST_NOT_SENT", reason=stop_message,
                                  action="không gửi do lỗi request trước")
            break
    return results


def _bump(metrics: dict | None, key: str, amount: int = 1) -> None:
    if metrics is not None:
        metrics[key] = metrics.get(key, 0) + amount


def _log_solve_outcome(file_key: str | None, request: SolveRequest, outcome: ParseOutcome,
                       settings: Settings) -> None:
    if not file_key:
        return
    context = {"model": settings.model,
               "reasoning": (request.body.get("reasoning") or {}).get("effort"),
               "question_ids": [item.question.id for item in request.questions],
               "max_output_tokens": request.body.get("max_output_tokens")}
    if outcome.request_error is not None:
        log_diagnostic(file_key, "solve", event="request_error", code=outcome.request_error["code"],
                      reason=outcome.request_error["reason"], raw=outcome.request_error.get("raw"),
                      action="không retry; trả câu lỗi", **context)
        return
    if outcome.salvaged:
        log_diagnostic(file_key, "solve", event="response_incomplete_salvaged",
                       salvaged=outcome.salvaged, expected=len(request.questions),
                       action="giữ các câu đã hoàn chỉnh; câu còn lại báo thiếu")
    for qid, error in outcome.question_errors.items():
        log_diagnostic(file_key, "solve", event="question_error", question_id=qid, code=error["code"],
                      reason=error["reason"], raw=error.get("raw"),
                      action="giữ câu lỗi, không chạy lại", **context)
    for qid, messages in outcome.warnings.items():
        for text in messages:
            log_diagnostic(file_key, "solve", event="field_warning", question_id=qid,
                          code=text.split(":", 1)[0], message=text,
                          action="giữ đáp án, ghi cảnh báo", **context)
