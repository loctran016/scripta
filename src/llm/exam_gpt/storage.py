"""Ghi JSON nguyên tử, giữ bản sao và nhật ký thay đổi dữ liệu."""

import json
import os
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.core import common


def write_json(path: Path, data: Any, *, reason: str) -> None:
    """Sao lưu tệp hiện có và ghi nhật ký trước khi thay thế."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(data, stream, ensure_ascii=False, indent=2)
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        backup = None
        if path.exists():
            backup_dir = common.ROOT_DIR / ".cache" / "exam_gpt" / "backups" / common.make_file_key(path)
            backup_dir.mkdir(parents=True, exist_ok=True)
            backup = backup_dir / f"{timestamp}.json"
            shutil.copy2(path, backup)
        journal = common.ROOT_DIR / "docs" / "DATA_CHANGES.md"
        journal.parent.mkdir(parents=True, exist_ok=True)
        with journal.open("a", encoding="utf-8") as handle:
            handle.write(f"{timestamp} | {path} | ghi JSON nguyên tử | {reason} | {backup or 'không có bản gốc'}\n")
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)
