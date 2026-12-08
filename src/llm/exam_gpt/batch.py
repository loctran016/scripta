"""Gửi và khôi phục Batch API; ghép đầu ra bằng custom_id."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
import time
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from src.llm.exam_logging import log_print as print
from .books import BookStore, _field
from .config import Settings
from .events import log_diagnostic, log_event, redact
from .solve import (REQUEST_RESPONSE_INCOMPLETE, REQUEST_RESPONSE_NOT_COMPLETED, SolveRequest,
                    _is_retryable_error, _labels, _retry_delay, add_usage, parse_response,
                    result_cache_path)
from .storage import write_json

_ACTIVE = {"submitting", "validating", "in_progress", "finalizing", "cancelling"}


def _wait_seconds() -> float:
    try:
        value = float(os.getenv("EXAM_GPT_BATCH_WAIT", "600"))
    except ValueError:
        return 600.0
    return value if math.isfinite(value) and value > 0 else 600.0


def _sent_time(state: dict) -> str:
    raw = str(state.get("created_at") or "")
    try:
        return datetime.fromisoformat(raw).astimezone().strftime("%H:%M %d/%m")
    except ValueError:
        return raw or "không rõ"


def _read_state(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError("Không đọc được trạng thái batch; dừng để tránh gửi trùng.") from exc
    if not isinstance(state, dict):
        raise ValueError("Trạng thái batch không hợp lệ; dừng để tránh gửi trùng.")
    return state


def pending_ids(path: Path) -> set[str]:
    state = _read_state(path)
    if state.get("status") not in _ACTIVE:
        return set()
    mapping = state.get("custom_ids", {})
    if not isinstance(mapping, dict) or not mapping or any(not isinstance(values, list) or not values for values in mapping.values()):
        raise ValueError("Ánh xạ batch không hợp lệ; dừng để tránh gửi trùng.")
    return {qid for values in mapping.values() if isinstance(values, list) for qid in values}


@contextmanager
def _batch_lock(path: Path) -> Iterator[None]:
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = path.with_suffix(".lock")
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError as exc:
        created = "không rõ"
        try:
            created = datetime.fromtimestamp(lock.stat().st_mtime, tz=timezone.utc).isoformat()
        except OSError:
            pass
        raise RuntimeError(
            f"Batch đang được xử lý bởi tiến trình khác. File lock: {lock} (tạo lúc {created}). "
            "Kiểm tra tiến trình cũ đã dừng chưa trước khi tự xóa file này.") from exc
    try:
        os.close(fd)
        yield
    finally:
        lock.unlink(missing_ok=True)


def _custom_id(file_key: str, request: SolveRequest, index: int) -> str:
    item = request.questions[0]
    prefix = re.sub(r"[^A-Za-z0-9_-]", "_", file_key)[:100]
    return f"{prefix}__g{item.group_id}__{item.kind}__{index}"


def _make_lines(file_key: str, requests: list[SolveRequest]) -> list[dict]:
    return [{"custom_id": _custom_id(file_key, req, index), "method": "POST",
             "url": "/v1/responses", "body": req.body} for index, req in enumerate(requests)]


def _fingerprint(lines: list[dict]) -> str:
    return hashlib.sha256(json.dumps(lines, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def _call_with_retry(operation: Any, settings: Settings, metrics: dict | None, file_key: str,
                     question_ids: list[str], operation_name: str) -> Any:
    for attempt in range(settings.max_retries):
        try:
            return operation()
        except Exception as exc:
            message = redact(str(exc))
            if not _is_retryable_error(exc) or attempt + 1 >= settings.max_retries:
                raise RuntimeError(
                    f"Lỗi Batch API {operation_name} {type(exc).__name__}: {message}") from exc
            log_diagnostic(file_key, "batch", event="retry",
                           question_id=question_ids[0] if len(question_ids) == 1 else question_ids,
                           attempt=attempt + 1, error_class=type(exc).__name__, message=message)
            if metrics is not None:
                metrics["retries"] = metrics.get("retries", 0) + 1
            time.sleep(_retry_delay(attempt))
    raise RuntimeError(f"Không thể thực hiện Batch API {operation_name}.")


def _jsonl_output(client: Any, file_id: str | None, settings: Settings, metrics: dict | None,
                  file_key: str, question_ids: list[str]) -> tuple[list[dict], list[dict]]:
    """Đọc JSONL; trả các dòng hợp lệ và các dòng hỏng kèm vị trí/nội dung xem trước."""
    if not file_id:
        return [], []
    response = _call_with_retry(lambda: client.files.content(file_id), settings, metrics,
                                file_key, question_ids, "files.content")
    text = _field(response, "text", "")
    if callable(text):
        text = text()
    if isinstance(text, bytes):
        text = text.decode("utf-8")
    rows: list[dict] = []
    corrupted: list[dict] = []
    for number, line in enumerate(str(text).splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            corrupted.append({"source": file_id, "line": number, "preview": line[:200]})
            continue
        if isinstance(row, dict):
            rows.append(row)
        else:
            corrupted.append({"source": file_id, "line": number, "preview": line[:200]})
    return rows, corrupted


RECOMMENDED = "RECOMMENDED"
UNCERTAIN = "UNCERTAIN"
NOT_RECOMMENDED = "NOT_RECOMMENDED"
_RETRY_RANK = {RECOMMENDED: 0, UNCERTAIN: 1, NOT_RECOMMENDED: 2}


@dataclass(frozen=True)
class SyncCandidate:
    question_id: str
    code: str
    retry: str
    detail: str


@dataclass
class BatchOutcome:
    results: dict[str, dict]
    candidates: list[SyncCandidate]
    report: dict[str, Any]


def _retry_for_status(status_code: Any) -> str:
    if status_code == 429 or (isinstance(status_code, int) and status_code >= 500):
        return RECOMMENDED
    if isinstance(status_code, int) and status_code in {400, 401, 403, 404}:
        return NOT_RECOMMENDED
    return UNCERTAIN


def _retry_for_api_error(code: str, message: str) -> str:
    text = f"{code} {message}".casefold()
    if "insufficient_quota" in text:
        return NOT_RECOMMENDED
    if any(marker in text for marker in ("rate_limit", "timeout", "server_error", "internal", "overloaded")):
        return RECOMMENDED
    if any(marker in text for marker in ("invalid_request", "authentication", "permission",
                                         "model_not_found", "invalid_api_key")):
        return NOT_RECOMMENDED
    return UNCERTAIN


def _response_usage(response: Any) -> Any:
    if not isinstance(response, dict):
        return {}
    body = response.get("body")
    return body.get("usage") or {} if isinstance(body, dict) else {}


def _response_error(response: Any) -> tuple[str, str]:
    if not isinstance(response, dict):
        return "", ""
    body = response.get("body")
    error = body.get("error") if isinstance(body, dict) else None
    if not isinstance(error, dict):
        return "", ""
    return str(error.get("code") or ""), str(error.get("message") or "")


def _outcome_from_state(state: dict, requests: list[SolveRequest]) -> BatchOutcome:
    known = {item.question.id for request in requests for item in request.questions}
    candidates = []
    for entry in state.get("candidates") or []:
        if isinstance(entry, dict) and entry.get("question_id") in known:
            candidates.append(SyncCandidate(
                str(entry["question_id"]), str(entry.get("code") or "UNKNOWN_ERROR"),
                str(entry.get("retry") or UNCERTAIN), str(entry.get("detail") or "")))
    return BatchOutcome({}, candidates, dict(state.get("report") or {}))


def _read_outputs(output_rows: list[dict], error_rows: list[dict], request_by_id: dict[str, SolveRequest],
                  formula_mode: str, settings: Settings, books: list[BookStore], metrics: dict | None,
                  file_key: str, batch_info: dict) -> tuple[dict[str, dict], list[SyncCandidate], list[dict], int, list[Any]]:
    valid: dict[str, dict] = {}
    candidates: dict[str, SyncCandidate] = {}
    request_errors: dict[str, dict] = {}
    warning_questions = 0
    unknown: list[Any] = []
    all_rows = [*output_rows, *error_rows]
    id_counts = Counter(row.get("custom_id") for row in all_rows
                        if isinstance(row.get("custom_id"), str))
    handled: set[str] = set()

    def bump(key: str, amount: int = 1) -> None:
        if metrics is not None:
            metrics[key] = metrics.get(key, 0) + amount
    def mark(request: SolveRequest, custom_id: str, code: str, retry: str, detail: str, *,
             http_status: Any = None, raw: Any = None, parse_status: str = "",
             validation_status: str = "") -> None:
        bump("request_errors")
        question_ids = [item.question.id for item in request.questions]
        request_errors[custom_id] = {"custom_id": custom_id, "code": code, "retry": retry,
                                     "detail": detail, "question_ids": question_ids}
        log_diagnostic(file_key, "batch", event="request_error", **batch_info,
                       custom_id=custom_id, http_status=http_status, error_code=code,
                       message=detail, question_ids=question_ids, question_count=len(question_ids),
                       parse_status=parse_status, validation_status=validation_status,
                       retry_class=retry, sync_candidate=retry != NOT_RECOMMENDED,
                       action=("đưa vào Sync candidates" if retry != NOT_RECOMMENDED
                               else "ghi nhận, không Sync"), raw=raw)
        for item in request.questions:
            qid = item.question.id
            if qid in valid:
                continue
            current = candidates.get(qid)
            if current is None or _RETRY_RANK[retry] > _RETRY_RANK[current.retry]:
                candidates[qid] = SyncCandidate(qid, code, retry, detail)

    for row in output_rows:
        custom_id = row.get("custom_id")
        response = row.get("response")
        add_usage(metrics, _response_usage(response), "batch")
        if not isinstance(custom_id, str):
            unknown.append(repr(custom_id))
            continue
        request = request_by_id.get(custom_id)
        if request is None:
            unknown.append(custom_id)
            continue
        if id_counts[custom_id] > 1:
            if custom_id not in handled:
                duplicate_rows = [entry for entry in all_rows if entry.get("custom_id") == custom_id]
                mark(request, custom_id, "BATCH_DUPLICATE_CUSTOM_ID", UNCERTAIN,
                     "custom_id xuất hiện nhiều lần trong output/error; không chọn bừa một kết quả",
                     raw=duplicate_rows)
            handled.add(custom_id)
            continue
        if custom_id in handled:
            continue
        handled.add(custom_id)
        if not isinstance(response, dict):
            mark(request, custom_id, "BATCH_RESPONSE_INVALID", UNCERTAIN,
                 "Trường response không phải object", raw=row, parse_status="invalid")
            continue
        body = response.get("body")
        status_code = response.get("status_code")
        if status_code != 200:
            error_code, error_message = _response_error(response)
            retry = (NOT_RECOMMENDED if "insufficient_quota" in f"{error_code} {error_message}".casefold()
                     else _retry_for_status(status_code))
            mark(request, custom_id, "BATCH_OUTPUT_NON_200", retry,
                 f"HTTP status {status_code!r}", http_status=status_code, raw=response)
            continue
        if not isinstance(body, dict):
            mark(request, custom_id, "BATCH_RESPONSE_INVALID", UNCERTAIN,
                 "Trường body không phải object", http_status=200, raw=row, parse_status="invalid")
            continue
        outcome = parse_response(request, body, formula_mode)
        if outcome.request_error is not None:
            error = outcome.request_error
            if error["code"] in {REQUEST_RESPONSE_INCOMPLETE, REQUEST_RESPONSE_NOT_COMPLETED}:
                mark(request, custom_id, "BATCH_RESPONSE_INCOMPLETE", UNCERTAIN, str(error["reason"]),
                     http_status=200, raw=error.get("raw"), parse_status="incomplete")
            else:
                mark(request, custom_id, "BATCH_RESPONSE_PARSE_ERROR", RECOMMENDED, str(error["reason"]),
                     http_status=200, raw=error.get("raw"), parse_status="error")
            log_event(file_key, "batch", "error", custom_id=custom_id,
                      error_class=str(error["code"]), message=str(error["reason"]))
            continue
        items_by_id = {item.question.id: item for item in request.questions}
        valid.update({qid: result for qid, result in outcome.results.items()
                      if result.get("status") != "error"})
        warning_questions += len(outcome.warnings)
        bump("warning_questions", len(outcome.warnings))
        bump("question_errors", len(outcome.question_errors))
        for qid, error in outcome.question_errors.items():
            candidates[qid] = SyncCandidate(qid, "BATCH_QUESTION_VALIDATION_ERROR", RECOMMENDED, error["reason"])
            log_diagnostic(file_key, "batch", event="question_error", **batch_info, custom_id=custom_id,
                          http_status=200, question_id=qid, code=str(error["code"]),
                          message=error["reason"], raw=error.get("raw"), parse_status="ok",
                          validation_status="question_error", retry_class=RECOMMENDED,
                          sync_candidate=True, action="đưa câu lỗi vào Sync candidates")
            log_event(file_key, "batch", "error", custom_id=custom_id,
                      error_class=str(error["code"]), message=f"{qid}: {error['reason']}")
        for qid, result in outcome.results.items():
            if result.get("status") == "error":
                retry = (NOT_RECOMMENDED if len(_labels(items_by_id[qid].question)) < 2 else UNCERTAIN)
                candidates[qid] = SyncCandidate(qid, "FIELD_ANSWER_NULL", retry,
                                                "Model trả answer=null; chưa có kết quả hợp lệ")
                log_diagnostic(file_key, "batch", event="question_error", **batch_info,
                              custom_id=custom_id, http_status=200, question_id=qid,
                              code="FIELD_ANSWER_NULL", message="Model trả answer=null",
                              parse_status="ok", validation_status="error",
                              retry_class=retry, sync_candidate=retry != NOT_RECOMMENDED,
                              action=("ghi nhận, không Sync" if retry == NOT_RECOMMENDED
                                      else "đưa vào Sync candidates; giữ answer-null warning"))
                log_event(file_key, "batch", "error", custom_id=custom_id,
                          error_class="FIELD_ANSWER_NULL", message=f"{qid}: answer=null")
        for qid, messages in outcome.warnings.items():
            for text in messages:
                log_diagnostic(file_key, "batch", event="field_warning", **batch_info,
                              custom_id=custom_id, question_id=qid, code=text.split(":", 1)[0],
                              message=text, action="giữ đáp án, ghi cảnh báo")
                log_event(file_key, "batch", "skip", custom_id=custom_id,
                          error_class=text.split(":", 1)[0], message=f"{qid}: {text}")
        for qid, result in outcome.results.items():
            if result["status"] != "error":
                write_json(result_cache_path(items_by_id[qid], books, settings, formula_mode), result,
                           reason="lưu kết quả Batch")

    for row in error_rows:
        custom_id = row.get("custom_id")
        if not isinstance(custom_id, str):
            unknown.append(repr(custom_id))
            continue
        request = request_by_id.get(custom_id)
        if request is None:
            unknown.append(custom_id)
            continue
        if custom_id in handled:
            continue
        handled.add(custom_id)
        if id_counts[custom_id] > 1:
            duplicate_rows = [entry for entry in all_rows if entry.get("custom_id") == custom_id]
            mark(request, custom_id, "BATCH_DUPLICATE_CUSTOM_ID", UNCERTAIN,
                 "custom_id xuất hiện nhiều lần trong output/error; không chọn bừa một kết quả",
                 raw=duplicate_rows)
            continue
        error = row.get("error")
        if isinstance(error, dict):
            code = str(error.get("code") or "UNKNOWN_ERROR")
            message = str(error.get("message") or "")
        else:
            code, message = "UNKNOWN_ERROR", str(error or "")
        detail = f"{code}: {message}".strip(": ")
        mark(request, custom_id, "BATCH_API_ERROR", _retry_for_api_error(code, message), detail, raw=row)
        log_event(file_key, "batch", "error", custom_id=custom_id,
                  error_class="BATCH_API_ERROR", message=detail)

    for custom_id, request in request_by_id.items():
        if custom_id in handled:
            continue
        handled.add(custom_id)
        mark(request, custom_id, "BATCH_OUTPUT_MISSING", RECOMMENDED,
             "Không có trong output lẫn error file")
        log_event(file_key, "batch", "error", custom_id=custom_id,
                  error_class="BATCH_OUTPUT_MISSING", message="Không có output lẫn error")

    return valid, sorted(candidates.values(), key=lambda c: c.question_id), list(request_errors.values()), warning_questions, unknown


def run_batch(client: Any, requests: list[SolveRequest], settings: Settings, formula_mode: str,
              books: list[BookStore], state_path: Path, file_key: str, *,
              metrics: dict | None = None, max_wait_seconds: float | None = None,
              context: dict | None = None, allow_resubmit: bool = False) -> BatchOutcome | None:
    if not requests:
        return BatchOutcome({}, [], {"requests": 0})
    if max_wait_seconds is None:
        max_wait_seconds = _wait_seconds()
    lines = _make_lines(file_key, requests)
    fingerprint = _fingerprint(lines)
    request_by_id = {line["custom_id"]: request for line, request in zip(lines, requests)}
    with _batch_lock(state_path):
        state = _read_state(state_path)
        if state.get("status") in _ACTIVE:
            if state.get("fingerprint") != fingerprint:
                raise ValueError(
                    "Nội dung câu hỏi khác batch đang chạy; dừng để tránh gửi trùng. "
                    "Theo dõi batch cũ bằng --no-ai-review (chỉ đúng khi batch cũ gửi từ bản chưa rà soát), "
                    "hoặc --cancel-batch rồi chạy lại để gửi bản hiện tại.")
            if not state.get("batch_id"):
                raise ValueError("Batch có thể đã được gửi nhưng chưa lưu được ID; kiểm tra trên OpenAI trước khi tiếp tục.")
            print(f"Đã tìm thấy batch {state['batch_id']} đang chạy (gửi lúc {_sent_time(state)}); "
                  f"tiếp tục theo dõi, không gửi lại.")
        elif (state.get("status") == "finished" and state.get("custom_ids")
              and state.get("fingerprint") != fingerprint and not allow_resubmit):
            raise ValueError(
                "Đề đã giải bằng nội dung câu khác (thường do rà soát Gemini vừa sửa câu); "
                "dừng để tránh gửi batch mới tốn token. Gửi lại bằng --rebatch.")
        elif state.get("status") == "finished_unresolved" and not allow_resubmit:
            if state.get("fingerprint") != fingerprint:
                previous_ids = {qid for values in (state.get("custom_ids") or {}).values()
                                if isinstance(values, list) for qid in values}
                current_ids = {item.question.id for request in requests for item in request.questions}
                log_diagnostic(file_key, "batch", code="BATCH_STATE_STALE",
                               new_question_count=len(current_ids - previous_ids),
                               changed_question_count=len(current_ids & previous_ids),
                               question_count=len(current_ids))
                raise ValueError(
                    "Nội dung câu hỏi đã khác batch trước (finished_unresolved); "
                    "chạy lại với --rebatch để gửi batch mới.")
            print("Batch trước còn câu chưa xử lý; không gửi batch mới (dùng --rebatch nếu muốn gửi lại).")
            return _outcome_from_state(state, requests)
        else:
            encoded = "".join(json.dumps(line, ensure_ascii=False) + "\n" for line in lines)
            state_path.parent.mkdir(parents=True, exist_ok=True)
            fd, temp_name = tempfile.mkstemp(prefix="batch-input-", suffix=".jsonl", dir=state_path.parent)
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                stream.write(encoded)
            input_path = Path(temp_name)
            with input_path.open("rb") as stream:
                uploaded = client.files.create(file=stream, purpose="batch")
            input_id = _field(uploaded, "id")
            if not input_id:
                raise RuntimeError("Không nhận được ID file batch.")
            state = {"batch_id": None, "input_file_id": input_id,
                     "custom_ids": {cid: [q.question.id for q in req.questions] for cid, req in request_by_id.items()},
                     "created_at": datetime.now(timezone.utc).isoformat(), "fingerprint": fingerprint,
                     "status": "submitting", "input_path": str(input_path), "context": context}
            write_json(state_path, state, reason="đánh dấu batch trước khi gửi")
            batch = client.batches.create(input_file_id=input_id, endpoint="/v1/responses", completion_window="24h",
                                          metadata={"run_id": fingerprint[:24]})
            batch_id = _field(batch, "id")
            if not batch_id:
                raise RuntimeError("Không nhận được ID batch; trạng thái gửi đã được lưu.")
            state.update(batch_id=batch_id, status="validating")
            write_json(state_path, state, reason="lưu ID batch sau khi gửi")
            log_event(file_key, "batch", "start", custom_id=batch_id, counts={"requests": len(lines)})
            print(f"Đã gửi batch {batch_id} ({len(lines)} yêu cầu); lần chạy sau sẽ theo dõi tiếp, không gửi lại.")
        deadline = time.monotonic() + max_wait_seconds
        question_ids = [item.question.id for request in requests for item in request.questions]
        last_status = None
        while True:
            batch = _call_with_retry(lambda: client.batches.retrieve(state["batch_id"]), settings,
                                     metrics, file_key, question_ids, "batches.retrieve")
            status = _field(batch, "status")
            if status not in _ACTIVE:
                break
            if status != last_status:
                print(f"Batch {state['batch_id']}: {status}; chờ tối đa {max_wait_seconds:g}s…")
                last_status = status
            if time.monotonic() >= deadline:
                print(f"CHƯA XONG: batch {state['batch_id']} vẫn {status} — batch chưa có kết quả, chưa xuất file. "
                      f"Chạy lại lệnh này để tiếp tục theo dõi "
                      f"(đặt EXAM_GPT_BATCH_WAIT=<giây> để chờ lâu hơn, mặc định {max_wait_seconds:g}s).")
                return None
            time.sleep(min(5.0, max(0.0, deadline - time.monotonic())))
        if status not in {"completed", "failed", "expired", "cancelled"}:
            raise RuntimeError(f"Trạng thái batch không nhận diện: {status}")
        output_rows, output_corrupted = _jsonl_output(
            client, _field(batch, "output_file_id"), settings, metrics, file_key, question_ids)
        error_rows, error_corrupted = _jsonl_output(
            client, _field(batch, "error_file_id"), settings, metrics, file_key, question_ids)
        batch_info = {"batch_id": state.get("batch_id"), "batch_status": status,
                      "output_file_id": _field(batch, "output_file_id"),
                      "error_file_id": _field(batch, "error_file_id")}
        valid, candidates, request_errors, warning_questions, unknown = _read_outputs(
            output_rows, error_rows, request_by_id, formula_mode, settings, books, metrics, file_key, batch_info)
        for entry in output_corrupted + error_corrupted:
            log_diagnostic(file_key, "batch", event="jsonl_corrupted", **batch_info, **entry)
        total_questions = sum(len(request.questions) for request in request_by_id.values())
        passed_requests = sum(1 for request in request_by_id.values()
                              if all(item.question.id in valid for item in request.questions))
        report = {"batch_id": state.get("batch_id"), "batch_status": status,
                  "requests": len(request_by_id), "pass_requests": passed_requests,
                  "question_count": total_questions, "pass_questions": len(valid),
                  "warning_questions": warning_questions, "error_questions": len(candidates),
                  "request_errors": request_errors,
                  "unknown_custom_ids": sorted({str(value) for value in unknown}),
                  "passed_custom_ids": sorted(cid for cid, request in request_by_id.items()
                                              if all(item.question.id in valid for item in request.questions)),
                  "unresolved_custom_ids": sorted(cid for cid, request in request_by_id.items()
                                                     if any(item.question.id in {c.question_id for c in candidates}
                                                            for item in request.questions)),
                  "corrupted_lines": output_corrupted + error_corrupted}
        state.update(status="finished_unresolved" if candidates else "finished", batch_status=status,
                     candidates=[{"question_id": c.question_id, "code": c.code, "retry": c.retry,
                                  "detail": c.detail} for c in candidates],
                     report=report,
                     output_file_id=_field(batch, "output_file_id"),
                     error_file_id=_field(batch, "error_file_id"),
                     processed_at=datetime.now(timezone.utc).isoformat(),
                     raw_error_rows=error_rows,
                     raw_failed_output_rows=[row for row in output_rows
                                             if isinstance(row.get("custom_id"), str)
                                             and row.get("custom_id") in {entry["custom_id"]
                                                                           for entry in request_errors}])
        write_json(state_path, state, reason="hoàn tất xử lý batch")
        log_event(file_key, "batch", "ok", custom_id=state["batch_id"],
                  counts={"completed": len(valid), "candidates": len(candidates),
                          "corrupted": len(output_corrupted) + len(error_corrupted)})
        return BatchOutcome(valid, candidates, report)


def cancel_batch(client: Any, state_path: Path, file_key: str) -> str:
    """Hủy batch đang chạy và đánh dấu state để lần chạy sau không bị chặn.

    Trả về trạng thái batch do API trả về; chuỗi rỗng nghĩa là không có batch đang chạy.
    """
    with _batch_lock(state_path):
        state = _read_state(state_path)
        if state.get("status") not in _ACTIVE:
            return ""
        batch_id = state.get("batch_id")
        if not batch_id:
            raise ValueError("Batch có thể đã được gửi nhưng chưa lưu ID; kiểm tra trên OpenAI trước khi hủy.")
        try:
            batch = client.batches.cancel(batch_id)
        except Exception as exc:
            raise RuntimeError(f"Không hủy được batch {batch_id}: {redact(str(exc))}") from exc
        status = str(_field(batch, "status") or "cancelling")
        if status in {"completed", "failed", "expired"}:
            raise ValueError(f"Batch {batch_id} đã kết thúc ({status}); không cần hủy. "
                             "Chạy lại kèm --rebatch nếu muốn gửi nội dung hiện tại.")
        state.update(status="cancelled", batch_status=status,
                     cancelled_at=datetime.now(timezone.utc).isoformat())
        write_json(state_path, state, reason="hủy batch theo yêu cầu")
        log_event(file_key, "batch", "skip", custom_id=batch_id,
                  message=f"người dùng hủy batch (status={status})")
    return status
