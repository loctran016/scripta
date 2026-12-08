"""Chọn sách và quản lý vector store độc lập cho hệ giải đề mới."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.core import common
from .storage import write_json


@dataclass(frozen=True)
class BookStore:
    path: Path
    sha256: str
    vector_store_id: str
    file_id: str
    chunk: int
    overlap: int


def _field(value: Any, name: str, default: Any = None) -> Any:
    return value.get(name, default) if isinstance(value, dict) else getattr(value, name, default)


def _read_json(path: Path) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except (OSError, UnicodeError, ValueError):
        return {}


def _file_config_path(exam_file: Path) -> Path:
    return common.ROOT_DIR / ".cache" / "exam_gpt" / common.make_file_key(exam_file) / "vectorstore.json"


def _config_path(source: Path) -> Path:
    return source / ".vectorstore.json" if source.is_dir() else _file_config_path(source)


def _saved_paths(config: dict) -> list[Path]:
    entries = config.get("books")
    if not isinstance(entries, list):
        entries = [config]
    return [Path(entry["book_path"]) for entry in entries
            if isinstance(entry, dict) and isinstance(entry.get("book_path"), str)]


def _find_default(source: Path) -> list[Path]:
    if source.is_file():
        saved = _saved_paths(_read_json(_file_config_path(source)))
        if saved:
            return saved
    directory = source if source.is_dir() else source.parent
    root = common.DE_THI_DIR.resolve()
    directory = directory.resolve()
    inside = directory == root or root in directory.parents
    while True:
        saved = _saved_paths(_read_json(directory / ".vectorstore.json"))
        if saved:
            return saved
        if not inside or directory == root or directory.parent == directory:
            return []
        directory = directory.parent


def select_books(source: Path, explicit: list[str] | None, *, yes: bool, interactive: bool) -> list[Path]:
    """Ưu tiên lựa chọn CLI, sau đó cấu hình file/thư mục gần nhất."""
    source = Path(source).resolve()
    if explicit:
        chosen, _ = common.resolve_inputs("", [], explicit)
    else:
        current = _find_default(source)
        if yes or not interactive:
            chosen = current
        else:
            label = ", ".join(p.name for p in current) if current else "chưa có"
            selected = common.prompt_dropped_paths(
                f"Sách hiện tại: {label} — Enter để giữ, nhập/kéo thả file sách (.md) để đổi.",
                "file", [".md"], True, label,
            )
            chosen = current if selected is None else selected
    if not chosen:
        raise ValueError("Chưa có sách. Chạy tương tác một lần hoặc truyền --book <file.md>.")
    paths = [Path(p).resolve() for p in chosen]
    if any(not path.is_file() or path.suffix.lower() != ".md" for path in paths):
        raise ValueError("Không tìm thấy file sách Markdown hợp lệ; hãy chọn lại hoặc truyền --book.")
    return list(dict.fromkeys(paths))


def _registry_path() -> Path:
    return common.ROOT_DIR / ".cache" / "exam_gpt" / "vector_stores.json"


def _verify_ready(client: Any, store_id: str, file_id: str, chunk: int, overlap: int,
                  *, max_wait_seconds: float = 300.0) -> None:
    deadline = time.monotonic() + max_wait_seconds
    while True:
        store = client.vector_stores.retrieve(store_id)
        status = _field(store, "status")
        if status == "completed":
            break
        if status != "in_progress" or time.monotonic() >= deadline:
            raise RuntimeError(f"Vector store chưa sẵn sàng (trạng thái: {status}).")
        time.sleep(min(2.0, max(0.0, deadline - time.monotonic())))
    file = client.vector_stores.files.retrieve(file_id, vector_store_id=store_id)
    if _field(file, "status") != "completed":
        raise RuntimeError("File sách trong vector store chưa sẵn sàng.")
    strategy = _field(file, "chunking_strategy")
    static = _field(strategy, "static")
    if (_field(strategy, "type") != "static" or
        _field(static, "max_chunk_size_tokens") != chunk or
        _field(static, "chunk_overlap_tokens") != overlap):
        raise RuntimeError("Chunking của file sách không khớp cấu hình yêu cầu.")


def ensure_store(client: Any, book_path: Path, chunk: int = 500, overlap: int = 100,
                 *, max_wait_seconds: float = 300.0) -> BookStore:
    """Tái sử dụng store theo hash và chunk; chỉ lưu sau khi xác nhận sẵn sàng."""
    if not 100 <= chunk <= 4096 or not 0 <= overlap <= chunk // 2:
        raise ValueError("Chunk phải từ 100 đến 4096; overlap không quá nửa chunk.")
    book_path = Path(book_path).resolve()
    if not book_path.is_file() or book_path.suffix.lower() != ".md":
        raise ValueError("Sách phải là file Markdown đang tồn tại.")
    digest = common.file_sha256(book_path)
    registry_path = _registry_path()
    registry = _read_json(registry_path)
    key = f"{digest}:{chunk}:{overlap}"
    entry = registry.get(key)
    if isinstance(entry, dict) and entry.get("vector_store_id") and entry.get("file_id"):
        _verify_ready(client, entry["vector_store_id"], entry["file_id"], chunk, overlap,
                      max_wait_seconds=max_wait_seconds)
        return BookStore(book_path, digest, entry["vector_store_id"], entry["file_id"], chunk, overlap)
    strategy = {"type": "static", "static": {"max_chunk_size_tokens": chunk, "chunk_overlap_tokens": overlap}}
    store = client.vector_stores.create(name=book_path.name)
    store_id = _field(store, "id")
    if not store_id:
        raise RuntimeError("OpenAI không trả về ID vector store.")
    with book_path.open("rb") as stream:
        uploaded = client.vector_stores.files.upload_and_poll(
            vector_store_id=store_id, file=stream, chunking_strategy=strategy,
            max_wait_seconds=max_wait_seconds,
        )
    file_id = _field(uploaded, "id")
    if _field(uploaded, "status") != "completed" or not file_id:
        raise RuntimeError("File sách chưa hoàn tất lập chỉ mục.")
    _verify_ready(client, store_id, file_id, chunk, overlap, max_wait_seconds=max_wait_seconds)
    registry[key] = {"vector_store_id": store_id, "file_id": file_id,
                     "name": book_path.name, "uploaded_at": datetime.now(timezone.utc).isoformat()}
    write_json(registry_path, registry, reason="đăng ký vector store cho sách")
    return BookStore(book_path, digest, store_id, file_id, chunk, overlap)


def save_selection(source: Path, books: list[BookStore]) -> None:
    now = datetime.now(timezone.utc).isoformat()
    entries = [{"vector_store_id": b.vector_store_id, "file_id": b.file_id, "book_name": b.path.name,
                "book_path": str(b.path), "book_sha256": b.sha256, "chunk": b.chunk,
                "overlap": b.overlap, "saved_at": now} for b in books]
    if not entries:
        raise ValueError("Không có sách để lưu.")
    payload = dict(entries[0])
    if len(entries) > 1:
        payload["books"] = entries
    path = _config_path(Path(source).resolve())
    existing = _read_json(path)
    old_entries = existing.get("books") if isinstance(existing.get("books"), list) else [existing]
    fields = ("vector_store_id", "file_id", "book_path", "book_sha256", "chunk", "overlap")
    if len(old_entries) == len(entries) and all(
        isinstance(old, dict) and all(old.get(field) == new.get(field) for field in fields)
        for old, new in zip(old_entries, entries)
    ):
        return
    write_json(path, payload, reason="lưu lựa chọn sách cho đề")
