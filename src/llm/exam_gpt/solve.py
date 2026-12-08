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

from openai import AuthenticationError, BadRequestError, NotFoundError, PermissionDeniedError
from src.core import common
from src.core.prompts import render_prompt
from src.llm.exam_logging import log_print as print
from . import retrieval
from .books import BookStore, _field
from .config import Settings
from .events import log_event, redact
from .preprocess import MATH_INTENT_RE, QuestionItem
from .retrieval import Passage, heading_for_quote, verify_quote
from .storage import write_json

PROMPT_VERSION = "exam-gpt-solver-v1"
_NULL_STRING = {"type": ["string", "null"]}
SCHEMA = {"type": "object", "additionalProperties": False, "required": ["results"],
          "properties": {"results": {"type": "array", "items": {
              "type": "object", "additionalProperties": False,
              "required": ["id", "answer", "explanation", "hint", "formula_work", "source_ids", "quote", "grounded"],
              "properties": {"id": {"type": "string"}, "answer": _NULL_STRING,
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


def _labels(q: QuestionItem) -> set[str]:
    return {match.group(1).upper() for opt in q.options
            if (match := re.match(r"^\s*([A-D])\s*[.)]\s*(\S.*)", opt, re.I))
            and not match.group(2).strip().casefold().startswith(("đáp án trống", "đáp án trùng"))}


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
                    "input": [{"role": "developer", "content": [{"type": "input_text", "text": render_prompt("exam_gpt_solver", formula_mode=formula_mode)}]},
                              {"role": "user", "content": [{"type": "input_text", "text": json.dumps(payload, ensure_ascii=False)}]}],
                    "text": {"format": {"type": "json_schema", "name": "exam_results", "strict": True, "schema": SCHEMA}},
                    "max_output_tokens": len(chunk) * (
                        settings.long_out_tokens_per_q if kind == "long" else settings.out_tokens_per_q
                    )}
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


def parse_response(request: SolveRequest, response: Any, formula_mode: str) -> dict[str, dict[str, Any]]:
    if _field(response, "status") != "completed":
        raise ValueError("Phản hồi chưa hoàn tất")
    try:
        data = json.loads(_response_text(response))
    except (ValueError, TypeError) as exc:
        raise ValueError("JSON phản hồi không hợp lệ") from exc
    rows = data.get("results") if isinstance(data, dict) else None
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        raise ValueError("Thiếu danh sách kết quả")
    by_id = {row.get("id"): row for row in rows}
    expected = {item.question.id for item in request.questions}
    if len(rows) != len(by_id) or set(by_id) != expected:
        raise ValueError("Kết quả thiếu, trùng hoặc sai ID")
    results = {}
    required = set(SCHEMA["properties"]["results"]["items"]["required"])
    for item in request.questions:
        q = item.question
        row = by_id[q.id]
        if set(row) != required or not isinstance(row["explanation"], str):
            raise ValueError("Kết quả sai schema")
        if any(row[name] is not None and not isinstance(row[name], str) for name in ("answer", "hint", "formula_work", "quote")):
            raise ValueError("Kiểu trường kết quả không hợp lệ")
        if not isinstance(row["source_ids"], list) or not all(isinstance(s, str) for s in row["source_ids"]) or type(row["grounded"]) is not bool:
            raise ValueError("Nguồn không hợp lệ")
        if not set(row["source_ids"]).issubset(request.allowed[q.id]):
            raise ValueError("Nguồn không thuộc câu")
        labels = _labels(q)
        answer = row["answer"]
        if answer is not None and (answer not in labels or len(labels) < 2):
            raise ValueError("Nhãn đáp án không hợp lệ")
        has_math = bool(MATH_INTENT_RE.search(" ".join([q.stem, *q.options])))
        formula = row["formula_work"]
        if ((formula_mode == "off" or (formula_mode == "calc_only" and not has_math)) and formula is not None
            or formula_mode == "all" and not has_math and formula != "Không có phép tính"
            or (formula_mode == "all" or formula_mode == "calc_only" and has_math) and not formula):
            raise ValueError("formula_work không đúng chế độ")
        quote, note = verify_quote(row["quote"], row["source_ids"], request.sources, request.allowed[q.id], row["grounded"])
        status = "error" if answer is None else ("verified" if q.raw_key and answer == q.raw_key else "conflict" if q.raw_key else "ai_only")
        results[q.id] = {"group_id": item.group_id, "answer": answer, "status": status,
                         "hint": row["hint"], "formula_work": formula,
                         "explanation": row["explanation"] if answer else row["explanation"] or "Không xác định được đáp án.",
                         "textbook_excerpt": quote, "note_ref": note}
    return results


def result_cache_path(item: PreparedQuestion, books: list[BookStore], settings: Settings, formula_mode: str) -> Path:
    q = item.question
    identity = {"stem": unicodedata.normalize("NFC", q.stem), "options": [unicodedata.normalize("NFC", x) for x in q.options],
                "group": item.group_id, "books": [(b.sha256, b.chunk, b.overlap) for b in books],
                "top_k": settings.file_search_results, "model": settings.model,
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


def solve_sync(client: Any, requests: list[SolveRequest], settings: Settings, formula_mode: str,
               books: list[BookStore], *, metrics: dict | None = None,
               file_key: str | None = None) -> dict[str, dict[str, Any]]:
    results: dict[str, dict[str, Any]] = {}
    for request in requests:
        result = None
        split = False
        incomplete_retried = False
        for attempt in range(3):
            started = time.monotonic()
            try:
                response = client.responses.create(**request.body)
                usage = _field(response, "usage", {}) or {}
                if metrics is not None:
                    metrics["input_tokens"] = metrics.get("input_tokens", 0) + int(_field(usage, "input_tokens", 0) or 0)
                    metrics["output_tokens"] = metrics.get("output_tokens", 0) + int(_field(usage, "output_tokens", 0) or 0)
                if _field(response, "status") == "incomplete":
                    if len(request.questions) > 1 or incomplete_retried:
                        break
                    request = SolveRequest(
                        request.questions,
                        {**request.body, "max_output_tokens": request.body["max_output_tokens"] * 2},
                        request.sources,
                        request.allowed,
                    )
                    incomplete_retried = True
                    continue
                result = parse_response(request, response, formula_mode)
                if file_key:
                    log_event(file_key, "solve", "ok", duration=time.monotonic() - started,
                              model=settings.model, reasoning=request.body["reasoning"]["effort"],
                              response_id=_field(response, "id"), counts={"questions": len(request.questions)},
                              tokens={"input": _field(usage, "input_tokens", 0), "output": _field(usage, "output_tokens", 0)})
                break
            except (BadRequestError, AuthenticationError, PermissionDeniedError, NotFoundError) as exc:
                message = f"Lỗi OpenAI không thể thử lại: {type(exc).__name__}: {redact(str(exc))}"
                if file_key:
                    log_event(file_key, "solve", "error", duration=time.monotonic() - started,
                              model=settings.model, error_class=type(exc).__name__, message=redact(str(exc)))
                raise RuntimeError(message) from exc
            except Exception as exc:  # Lỗi provider hoặc JSON được thử lại; nhật ký chỉ nhận nội dung đã khử bí mật.
                if file_key:
                    log_event(file_key, "solve", "retry" if attempt < 2 else "error", duration=time.monotonic() - started,
                              model=settings.model, error_class=type(exc).__name__, message=redact(str(exc)))
                continue
        if result is None and len(request.questions) > 1:
            split = True
            result = solve_sync(client, make_requests_for_single(request, settings, formula_mode), settings, formula_mode, books,
                                metrics=metrics, file_key=file_key)
        if result is None:
            item = request.questions[0]
            result = {item.question.id: {"group_id": item.group_id, "answer": None, "status": "error",
                                        "hint": None, "formula_work": None, "explanation": "Không nhận được kết quả hợp lệ sau các lần thử.",
                                        "textbook_excerpt": None, "note_ref": "Không có trích dẫn từ sách"}}
        for item in request.questions:
            row = result[item.question.id]
            if row["status"] != "error" and not split:
                write_json(result_cache_path(item, books, settings, formula_mode), row, reason="lưu kết quả giải câu hỏi")
        results.update(result)
    return results


def make_requests_for_single(request: SolveRequest, settings: Settings, formula_mode: str) -> list[SolveRequest]:
    return [make_requests([item], settings, formula_mode)[0] for item in request.questions]
