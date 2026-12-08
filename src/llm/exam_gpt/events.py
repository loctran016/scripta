"""Nhật ký sự kiện compact và nhật ký chẩn đoán đầy đủ, không ghi khóa API."""

import json
import os
import re
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.core import common
from src.llm.exam_logging import cache_write_lock

_FIELDS = {"duration", "model", "reasoning", "request_id", "response_id", "vector_store_id",
           "custom_id", "cache", "counts", "tokens", "error_class", "message"}
_DIAGNOSTIC_FIELDS = ("question_id", "code", "actual", "expected", "action")

_RUN_ID = uuid.uuid4().hex[:12]
_DIAGNOSTIC_STRING_LIMIT = 8000
_SECRET_ENV = ("OPENAI_API_KEY", "GEMINI_API_KEY", "GEMINI_API_KEYS")
_SECRET_PATTERNS = (
    re.compile(r"sk-[A-Za-z0-9_-]{8,}"),
    re.compile(r"AIza[0-9A-Za-z_-]{20,}"),
    re.compile(r"(?i)bearer\s+[A-Za-z0-9._~+/=-]{8,}"),
)


def current_run_id() -> str:
    return _RUN_ID


def _hide_secrets(value: str) -> str:
    for name in _SECRET_ENV:
        for secret in os.getenv(name, "").split(","):
            secret = secret.strip()
            if secret:
                value = value.replace(secret, "[đã ẩn]")
    for pattern in _SECRET_PATTERNS:
        value = pattern.sub("[đã ẩn]", value)
    return value


def redact(value: Any) -> Any:
    """Khử bí mật cho nhật ký sự kiện compact; cắt ngắn để tệp không phình."""
    if isinstance(value, str):
        return _hide_secrets(value)[:300]
    if isinstance(value, dict):
        return {k: redact(v) for k, v in value.items()
                if "key" not in str(k).lower() and "secret" not in str(k).lower()}
    if isinstance(value, (list, tuple)):
        return [redact(v) for v in value]
    return value if value is None or isinstance(value, (int, float, bool)) else redact(str(value))


def _diagnostic_value(value: Any) -> Any:
    """Khử bí mật nhưng giữ gần đủ raw; chuỗi dài bị cắt và có đánh dấu rõ."""
    if isinstance(value, str):
        text = _hide_secrets(value)
        if len(text) > _DIAGNOSTIC_STRING_LIMIT:
            return (f"{text[:_DIAGNOSTIC_STRING_LIMIT]}"
                    f"…[truncated {len(text) - _DIAGNOSTIC_STRING_LIMIT} ký tự]")
        return text
    if isinstance(value, dict):
        return {str(key): _diagnostic_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_diagnostic_value(item) for item in value]
    return value if value is None or isinstance(value, (int, float, bool)) else _diagnostic_value(str(value))


def _safe_key(file_key: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", Path(file_key).name) or "unknown"


def _append_jsonl(path: Path, record: dict[str, Any]) -> None:
    """Append có khóa hệ điều hành; lỗi ghi nhật ký không được làm hỏng run."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with cache_write_lock(path), path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    except (OSError, TypeError, ValueError) as exc:
        try:
            sys.stderr.write(f"[log] Không ghi được nhật ký {path}: {type(exc).__name__}: {exc}\n")
        except Exception:
            # Lỗi của stderr cũng không được che exception đang được xử lý.
            pass


def log_event(file_key: str, stage: str, status: str, **fields: Any) -> None:
    if status not in {"start", "ok", "skip", "retry", "error"}:
        raise ValueError("Trạng thái sự kiện không hợp lệ")
    record = {"ts": datetime.now(timezone.utc).isoformat(), "stage": redact(stage), "status": status}
    record.update({key: redact(value) for key, value in fields.items() if key in _FIELDS})
    _append_jsonl(common.ROOT_DIR / "logs" / f"{_safe_key(file_key)}.events.jsonl", record)


def log_diagnostic(file_key: str | None, module: str, **fields: Any) -> None:
    """Ghi chẩn đoán append-only, không whitelist trường, giữ raw (có giới hạn)."""
    record = {"ts": datetime.now(timezone.utc).isoformat(), "run_id": _RUN_ID,
              "input": Path(file_key).name if file_key else "", "module": module,
              **{field: None for field in _DIAGNOSTIC_FIELDS}}
    record.update({str(key): _diagnostic_value(value) for key, value in fields.items()})
    if "severity" not in record:
        event = str(record.get("event", ""))
        if event == "request_not_sent":
            record["severity"] = "ERROR"
        elif event == "ocr_timeout":
            record["severity"] = "WARNING"
        elif "error" in event or "missing" in event or "corrupted" in event:
            record["severity"] = "ERROR"
        elif "warning" in event or "incomplete" in event or "filtered" in event:
            record["severity"] = "WARNING"
        else:
            record["severity"] = "INFO"
    path = common.ROOT_DIR / "logs" / "diagnostics" / f"{_safe_key(file_key or 'unknown')}.jsonl"
    _append_jsonl(path, record)
