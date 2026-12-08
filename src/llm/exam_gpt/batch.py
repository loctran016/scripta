"""Gửi và khôi phục Batch API; ghép đầu ra bằng custom_id."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import time
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from src.llm.exam_logging import log_print as print
from .books import BookStore, _field
from .config import Settings
from .events import log_event
from .solve import SolveRequest, make_requests_for_single, parse_response, result_cache_path, solve_sync
from .storage import write_json

_ACTIVE = {"submitting", "validating", "in_progress", "finalizing", "cancelling"}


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
        raise RuntimeError("Batch này đang được xử lý trong tiến trình khác.") from exc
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


def _jsonl_output(client: Any, file_id: str | None) -> list[dict]:
    if not file_id:
        return []
    response = client.files.content(file_id)
    text = _field(response, "text", "")
    if callable(text):
        text = text()
    if isinstance(text, bytes):
        text = text.decode("utf-8")
    rows = []
    for line in str(text).splitlines():
        try:
            row = json.loads(line)
            if isinstance(row, dict):
                rows.append(row)
        except ValueError:
            continue
    return rows


def run_batch(client: Any, requests: list[SolveRequest], settings: Settings, formula_mode: str,
              books: list[BookStore], state_path: Path, file_key: str, *,
              metrics: dict | None = None, max_wait_seconds: float = 60.0,
              context: dict | None = None) -> dict[str, dict] | None:
    if not requests:
        return {}
    lines = _make_lines(file_key, requests)
    fingerprint = _fingerprint(lines)
    request_by_id = {line["custom_id"]: request for line, request in zip(lines, requests)}
    with _batch_lock(state_path):
        state = _read_state(state_path)
        if state.get("status") in _ACTIVE:
            if state.get("fingerprint") != fingerprint:
                raise ValueError("Dữ liệu batch đang chạy đã khác; dừng để tránh gửi trùng.")
            if not state.get("batch_id"):
                raise ValueError("Batch có thể đã được gửi nhưng chưa lưu được ID; kiểm tra trên OpenAI trước khi tiếp tục.")
        else:
            encoded = "".join(json.dumps(line, ensure_ascii=False) + "\n" for line in lines)
            state_path.parent.mkdir(parents=True, exist_ok=True)
            fd, temp_name = tempfile.mkstemp(prefix="batch-input-", suffix=".jsonl", dir=state_path.parent)
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                stream.write(encoded)
            input_path = Path(temp_name)
            # JSONL là tệp mới có tên duy nhất; ghi nhật ký trước khi tải lên.
            from src.core import common
            journal = common.ROOT_DIR / "docs" / "DATA_CHANGES.md"
            journal.parent.mkdir(parents=True, exist_ok=True)
            with journal.open("a", encoding="utf-8") as stream:
                stream.write(f"{datetime.now(timezone.utc).isoformat()} | {input_path} | tạo JSONL | gửi Batch | không có bản gốc\n")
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
        deadline = time.monotonic() + max_wait_seconds
        while True:
            batch = client.batches.retrieve(state["batch_id"])
            status = _field(batch, "status")
            if status not in _ACTIVE:
                break
            if time.monotonic() >= deadline:
                print(f"Batch {state['batch_id']} đang {status}; chạy lại để tiếp tục theo dõi.")
                return None
            time.sleep(min(5.0, max(0.0, deadline - time.monotonic())))
        if status not in {"completed", "failed", "expired", "cancelled"}:
            raise RuntimeError(f"Trạng thái batch không nhận diện: {status}")
        output_rows = _jsonl_output(client, _field(batch, "output_file_id"))
        error_rows = _jsonl_output(client, _field(batch, "error_file_id"))
        valid: dict[str, dict] = {}
        completed_ids: set[str] = set()
        id_counts = Counter(row.get("custom_id") for row in output_rows)
        for row in output_rows:
            custom_id = row.get("custom_id")
            request = request_by_id.get(custom_id)
            response = row.get("response") or {}
            if not request or id_counts[custom_id] != 1 or custom_id in completed_ids or response.get("status_code") != 200:
                continue
            body = response.get("body") or {}
            try:
                parsed = parse_response(request, body, formula_mode)
            except (ValueError, TypeError):
                continue
            usage = body.get("usage") or {}
            if metrics is not None:
                input_tokens = int(usage.get("input_tokens", 0) or 0)
                output_tokens = int(usage.get("output_tokens", 0) or 0)
                metrics["input_tokens"] = metrics.get("input_tokens", 0) + input_tokens
                metrics["output_tokens"] = metrics.get("output_tokens", 0) + output_tokens
                metrics["batch_input_tokens"] = metrics.get("batch_input_tokens", 0) + input_tokens
                metrics["batch_output_tokens"] = metrics.get("batch_output_tokens", 0) + output_tokens
            valid.update(parsed)
            completed_ids.add(custom_id)
            for item in request.questions:
                result = parsed[item.question.id]
                if result["status"] != "error":
                    write_json(result_cache_path(item, books, settings, formula_mode), result, reason="lưu kết quả Batch")
        missing = [req for cid, req in request_by_id.items() if cid not in completed_ids]
        if missing:
            print(f"Batch {status}: {len(missing)} yêu cầu thiếu/lỗi ({len(error_rows)} dòng lỗi); chạy lại sync.")
            singles = [single for req in missing for single in make_requests_for_single(req, settings, formula_mode)]
            valid.update(solve_sync(client, singles, settings, formula_mode, books, metrics=metrics, file_key=file_key))
        state.update(status="finished", batch_status=status)
        write_json(state_path, state, reason="hoàn tất xử lý batch")
        log_event(file_key, "batch", "ok", custom_id=state["batch_id"], counts={"completed": len(completed_ids), "retried": len(missing)})
        return valid
