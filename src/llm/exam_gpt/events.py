"""Nhật ký sự kiện JSONL, không ghi khóa API."""

import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.core import common

_FIELDS = {"duration", "model", "reasoning", "request_id", "response_id", "vector_store_id",
           "custom_id", "cache", "counts", "tokens", "error_class", "message"}


def _safe(value: Any) -> Any:
    if isinstance(value, str):
        for name in ("OPENAI_API_KEY", "GEMINI_API_KEY", "GEMINI_API_KEYS"):
            for secret in os.getenv(name, "").split(","):
                if secret:
                    value = value.replace(secret, "[đã ẩn]")
        return re.sub(r"\bsk-[A-Za-z0-9_-]+", "[đã ẩn]", value)[:300]
    if isinstance(value, dict):
        return {k: _safe(v) for k, v in value.items() if "key" not in str(k).lower() and "secret" not in str(k).lower()}
    if isinstance(value, (list, tuple)):
        return [_safe(v) for v in value]
    return value if value is None or isinstance(value, (int, float, bool)) else _safe(str(value))


def log_event(file_key: str, stage: str, status: str, **fields: Any) -> None:
    if status not in {"start", "ok", "skip", "retry", "error"}:
        raise ValueError("Trạng thái sự kiện không hợp lệ")
    safe_key = re.sub(r"[^A-Za-z0-9._-]", "_", Path(file_key).name)
    directory = common.ROOT_DIR / "logs"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{safe_key}.events.jsonl"
    lock = path.with_suffix(path.suffix + ".lock")
    deadline = time.monotonic() + 10
    while True:
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            break
        except FileExistsError:
            if time.monotonic() >= deadline:
                raise TimeoutError("Không lấy được khóa nhật ký sự kiện")
            time.sleep(0.05)
    try:
        os.close(fd)
        record = {"ts": datetime.now(timezone.utc).isoformat(), "stage": _safe(stage), "status": status}
        record.update({key: _safe(value) for key, value in fields.items() if key in _FIELDS})
        with path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    finally:
        lock.unlink(missing_ok=True)
