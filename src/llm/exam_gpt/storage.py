"""Ghi JSON nguyên tử, giữ bản sao và nhật ký thay đổi dữ liệu."""

import json
import os
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.core import common


def _is_cache_path(path: Path) -> bool:
    try:
        path.resolve().relative_to((common.ROOT_DIR / ".cache").resolve())
        return True
    except ValueError:
        return False


def write_json(path: Path, data: Any, *, reason: str) -> None:
    """Ghi JSON nguyên tử; chỉ backup/ghi nhật ký cho dữ liệu ngoài .cache."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(data, stream, ensure_ascii=False, indent=2)
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        backup = None
        cache_path = _is_cache_path(path)
        if path.exists() and not cache_path:
            backup_dir = common.ROOT_DIR / ".cache" / "exam_gpt" / "backups" / common.make_file_key(path)
            backup_dir.mkdir(parents=True, exist_ok=True)
            backup = backup_dir / f"{timestamp}.json"
            shutil.copy2(path, backup)
        if not cache_path:
            journal = common.ROOT_DIR / "docs" / "DATA_CHANGES.md"
            journal.parent.mkdir(parents=True, exist_ok=True)
            with journal.open("a", encoding="utf-8") as handle:
                handle.write(f"{timestamp} | {path} | ghi JSON nguyên tử | {reason} | {backup or 'không có bản gốc'}\n")
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def copy_asset(source: Path, destination: Path) -> None:
    """Sao lưu ảnh đích trước khi thay thế nguyên tử."""
    source, destination = Path(source), Path(destination)
    if destination.is_file() and source.read_bytes() == destination.read_bytes():
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f".{destination.name}.", dir=destination.parent)
    os.close(fd)
    try:
        shutil.copy2(source, name)
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        backup = None
        if destination.exists():
            folder = common.ROOT_DIR / ".cache" / "exam_gpt" / "backups" / common.make_file_key(destination)
            folder.mkdir(parents=True, exist_ok=True)
            backup = folder / f"{timestamp}{destination.suffix}"
            shutil.copy2(destination, backup)
        journal = common.ROOT_DIR / "docs" / "DATA_CHANGES.md"
        journal.parent.mkdir(parents=True, exist_ok=True)
        with journal.open("a", encoding="utf-8") as handle:
            handle.write(f"{timestamp} | {destination} | sao chép ảnh nguyên tử | xuất ảnh đề | {backup or 'không có bản gốc'}\n")
        os.replace(name, destination)
    finally:
        Path(name).unlink(missing_ok=True)
