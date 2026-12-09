"""Chọn sách và quản lý vector store độc lập cho hệ giải đề mới."""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
import unicodedata
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

try:
    import readline  # noqa: F401
except ImportError:
    readline = None

from openai import NotFoundError
from src.core import common
from src.llm.exam_logging import log_print as print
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

def _book_search_dirs(hints: list[Path] | None) -> list[Path]:
    candidates = [*list(hints or []), common.DE_THI_DIR, common.ROOT_DIR / "workspace"]
    dirs: list[Path] = []
    seen: set[str] = set()
    for value in candidates:
        try:
            path = Path(value)
        except TypeError:
            continue
        directory = path if path.is_dir() else path.parent
        try:
            key = os.path.normcase(str(directory.resolve()))
        except OSError:
            key = str(directory)
        if directory.is_dir() and key not in seen:
            seen.add(key)
            dirs.append(directory)
    return dirs


def resolve_book_path(raw: str | None, sha256: str = "", *,
                      hints: list[Path] | None = None) -> Path | None:
    """Phân giải đường dẫn sách đã lưu, dùng lại cơ chế đường dẫn của common."""
    raw_value = str(raw or "").strip()
    if raw_value:
        candidate = common.to_wsl_path(raw_value)
        if not candidate.is_absolute():
            candidate = common.ROOT_DIR / candidate
        valid, _ = common.validate_paths([candidate], kind="file", exts=[".md"])
        if valid and (not sha256 or common.file_sha256(valid[0]) == sha256):
            return valid[0].resolve()
    if not sha256:
        return None
    for directory in _book_search_dirs(hints):
        for path in directory.rglob("*.md"):
            try:
                if path.is_file() and common.file_sha256(path) == sha256:
                    return path.resolve()
            except OSError:
                continue
    return None


def _file_config_path(exam_file: Path) -> Path:
    return common.ROOT_DIR / ".cache" / "exam_gpt" / common.make_file_key(exam_file) / "vectorstore.json"


def _config_path(source: Path) -> Path:
    return source / ".vectorstore.json" if source.is_dir() else _file_config_path(source)


def save_pending_selection(source: Path, paths: list[Path]) -> None:
    """Lưu sách đã xác nhận trước upload để lựa chọn còn lại khi upload lỗi."""
    now = datetime.now(timezone.utc).isoformat()
    entries = [{"book_path": str(path.resolve()), "book_name": path.name,
                "book_sha256": common.file_sha256(path), "vector_store_id": None,
                "saved_at": now} for path in paths]
    path = _config_path(Path(source).resolve())
    existing = _read_json(path)
    old_entries = existing.get("books") if isinstance(existing.get("books"), list) else [existing]
    if len(old_entries) == len(entries) and all(
        isinstance(old, dict) and
        old.get("book_path") == new["book_path"] and
        old.get("book_sha256") == new["book_sha256"]
        for old, new in zip(old_entries, entries)
    ):
        return
    payload = dict(entries[0])
    if len(entries) > 1:
        payload["books"] = entries
    write_json(path, payload, reason="lưu tạm sách vừa xác nhận")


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
            chosen = []
            seen = set()
            label = ", ".join(p.name for p in current) if current else "chưa có"
            print(f"Sách hiện tại: {label}")
            for stream in (sys.stdin, sys.stdout, sys.stderr):
                if hasattr(stream, "reconfigure"):
                    stream.reconfigure(encoding="utf-8", errors="replace")
            while True:
                try:
                    raw = input("Enter để xác nhận, hoặc kéo thả thêm sách (.md): ")
                except (EOFError, KeyboardInterrupt):
                    print()
                    raw = ""
                raw = unicodedata.normalize("NFC", common._fix_surrogates(str(raw or "").strip()))
                if not raw:
                    chosen = chosen or current
                    break
                paths = common.parse_dropped_paths(raw)
                valid, rejected = common.validate_paths(paths, kind="file", exts=[".md"])
                for bad_path, reason in rejected:
                    print(f"Không chọn được {bad_path}: {reason}")
                for path in valid:
                    identity = os.path.normcase(os.path.normpath(str(path.resolve())))
                    if identity in seen:
                        continue
                    seen.add(identity)
                    chosen.append(path.resolve())
                    print(f"Đã chọn: {path.name}")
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
        raise RuntimeError(f"File sách trong vector store chưa sẵn sàng (trạng thái: {_field(file, 'status')}).")
    strategy = _field(file, "chunking_strategy")
    static = _field(strategy, "static")
    if (_field(strategy, "type") != "static" or
        _field(static, "max_chunk_size_tokens") != chunk or
        _field(static, "chunk_overlap_tokens") != overlap):
        raise RuntimeError("Chunking của file sách không khớp cấu hình yêu cầu.")


MAX_STORE_FILES = 500
STORE_EXPIRATION_DAYS = 30
STORE_FILE_LIST_PAGE_SIZE = 100
MAX_STORE_FILE_LIST_PAGES = (MAX_STORE_FILES + STORE_FILE_LIST_PAGE_SIZE - 1) // STORE_FILE_LIST_PAGE_SIZE + 1
_EXPIRES_AFTER = {"anchor": "last_active_at", "days": STORE_EXPIRATION_DAYS}


def _validate_chunk(chunk: int, overlap: int) -> None:
    if not 100 <= chunk <= 4096 or not 0 <= overlap <= chunk // 2:
        raise ValueError("Chunk phải từ 100 đến 4096; overlap không quá nửa chunk.")


def _store_fingerprint(entries: list[dict[str, Any]]) -> str:
    rows = sorted(({"book_sha256": entry["book_sha256"], "chunk": entry["chunk"],
                    "overlap": entry["overlap"]} for entry in entries),
                  key=lambda row: (row["book_sha256"], row["chunk"], row["overlap"]))
    return hashlib.sha256(json.dumps(rows, sort_keys=True, ensure_ascii=False)
                          .encode("utf-8")).hexdigest()


def _wait_store(client: Any, store_id: str, max_wait_seconds: float) -> Any:
    deadline = time.monotonic() + max_wait_seconds
    while True:
        store = client.vector_stores.retrieve(store_id)
        status = _field(store, "status")
        if status == "completed":
            return store
        if status != "in_progress" or time.monotonic() >= deadline:
            raise RuntimeError(f"Vector store chưa sẵn sàng (trạng thái: {status}).")
        time.sleep(min(2.0, max(0.0, deadline - time.monotonic())))


def _file_chunk_ok(client: Any, store_id: str, file_id: str, chunk: int, overlap: int) -> bool:
    file = client.vector_stores.files.retrieve(file_id, vector_store_id=store_id)
    if _field(file, "status") != "completed":
        return False
    strategy = _field(file, "chunking_strategy")
    static = _field(strategy, "static")
    return (_field(strategy, "type") == "static"
            and _field(static, "max_chunk_size_tokens") == chunk
            and _field(static, "chunk_overlap_tokens") == overlap)


def _list_store_files(client: Any, store_id: str) -> list[Any]:
    files: list[Any] = []
    after: str | None = None
    seen_cursors: set[str] = set()
    for _ in range(MAX_STORE_FILE_LIST_PAGES):
        params = {"vector_store_id": store_id, "limit": STORE_FILE_LIST_PAGE_SIZE}
        if after is not None:
            params["after"] = after
        try:
            page = client.vector_stores.files.list(**params)
        except Exception as exc:
            raise RuntimeError(f"Không liệt kê được đầy đủ file của vector store {store_id}.") from exc
        rows = _field(page, "data", None)
        if not isinstance(rows, (list, tuple)):
            raise RuntimeError(f"SDK trả danh sách file không hợp lệ cho vector store {store_id}.")
        rows = list(rows)
        files.extend(rows)
        if len(files) > MAX_STORE_FILES:
            raise ValueError(f"Vector store {store_id} đã vượt giới hạn {MAX_STORE_FILES} file.")
        has_more = _field(page, "has_more", None)
        if has_more is False or (has_more is None and len(rows) < STORE_FILE_LIST_PAGE_SIZE):
            return files
        if not rows:
            if has_more:
                raise RuntimeError(f"Vector store {store_id} báo còn trang nhưng không trả file.")
            return files
        cursor = str(_field(rows[-1], "id") or "")
        if not cursor or cursor in seen_cursors:
            raise RuntimeError(f"Phân trang file của vector store {store_id} bị lặp hoặc thiếu cursor.")
        seen_cursors.add(cursor)
        after = cursor
    raise RuntimeError(
        f"Không thể đọc hết file của vector store {store_id} trong "
        f"{MAX_STORE_FILE_LIST_PAGES} trang an toàn.")


def _reuse_store(client: Any, entry: dict, entries: list[dict[str, Any]], chunk: int, overlap: int,
                 max_wait_seconds: float) -> dict[str, Any] | None:
    store_id = str(entry.get("vector_store_id") or "")
    if not store_id:
        return None
    stored_expiry = entry.get("expires_at")
    if isinstance(stored_expiry, (int, float)) and stored_expiry <= time.time():
        return None
    try:
        store = _wait_store(client, store_id, max_wait_seconds)
    except (NotFoundError, RuntimeError):
        return None
    server_expiry = _field(store, "expires_at", None)
    if isinstance(server_expiry, (int, float)) and server_expiry <= time.time():
        return None
    policy = _field(store, "expires_after", None)
    if _field(policy, "anchor") != "last_active_at" or _field(policy, "days") != STORE_EXPIRATION_DAYS:
        update = getattr(client.vector_stores, "update", None)
        if callable(update):
            try:
                update(store_id, expires_after=_EXPIRES_AFTER)
            except Exception as exc:  # noqa: BLE001 - chỉ cảnh báo, vẫn dùng được store
                print(f"Cảnh báo: không cập nhật được hạn vector store {store_id}: {exc}")
    expected = {str(item["book_sha256"]): item for item in entries}
    listed_files = _list_store_files(client, store_id)
    listed_by_id = {str(_field(item, "id") or ""): item for item in listed_files
                    if _field(item, "id")}
    files: dict[str, str] = {}
    stored = entry.get("files") if isinstance(entry.get("files"), dict) else {}
    for sha, file_id in stored.items():
        sha, file_id = str(sha), str(file_id or "")
        listed = listed_by_id.get(file_id)
        attributes = _field(listed, "attributes", {}) or {}
        listed_sha = str(_field(attributes, "book_sha256") or "")
        if (sha not in expected or not file_id or listed is None
                or (listed_sha and listed_sha != sha)):
            continue
        try:
            if _file_chunk_ok(client, store_id, file_id, chunk, overlap):
                files[sha] = file_id
        except NotFoundError:
            continue
        except Exception:  # noqa: BLE001 - file hỏng/không xác thực được thì upload lại
            continue
    missing = {sha for sha in expected if sha not in files}
    for item in listed_files:
        sha = str((_field(item, "attributes", {}) or {}).get("book_sha256") or "")
        file_id = str(_field(item, "id") or "")
        if sha not in missing or not file_id or _field(item, "status") != "completed":
            continue
        try:
            if _file_chunk_ok(client, store_id, file_id, chunk, overlap):
                files[sha] = file_id
                missing.discard(sha)
        except Exception:  # noqa: BLE001 - file không xác thực được thì upload bù
            continue
    return {"vector_store_id": store_id, "files": files,
            "total": len(listed_files)}


def _cleanup_uploads(client: Any, store_id: str, uploaded_ids: list[str], created: bool) -> None:
    ids = list(uploaded_ids)
    if not ids and created:
        try:
            listing = client.vector_stores.files.list(vector_store_id=store_id)
            rows = _field(listing, "data", None)
            if rows is None:
                rows = list(listing) if not isinstance(listing, dict) else []
            ids = [str(_field(item, "id")) for item in rows if _field(item, "id")]
        except Exception as cleanup_exc:  # noqa: BLE001 - dọn dẹp chỉ cảnh báo
            print(f"Cảnh báo: không xác định được file sách tạm của vector store {store_id}: {cleanup_exc}")
    for uploaded_id in ids:
        try:
            client.vector_stores.files.delete(uploaded_id, vector_store_id=store_id)
        except Exception as cleanup_exc:  # noqa: BLE001
            print(f"Cảnh báo: không xóa được file sách tạm {uploaded_id}: {cleanup_exc}")
        try:
            client.files.delete(uploaded_id)
        except Exception as cleanup_exc:  # noqa: BLE001
            print(f"Cảnh báo: không xóa được file OpenAI tạm {uploaded_id}: {cleanup_exc}")
    if created:
        try:
            client.vector_stores.delete(store_id)
        except Exception as cleanup_exc:  # noqa: BLE001
            print(f"Cảnh báo: không xóa được vector store tạm {store_id}: {cleanup_exc}")


def ensure_stores(client: Any, paths: list[Path], chunk: int = 500, overlap: int = 100,
                  *, max_wait_seconds: float = 300.0) -> list[BookStore]:
    """Tạo/tái sử dụng MỘT vector store chung cho bộ sách; không phụ thuộc thứ tự chọn."""
    _validate_chunk(chunk, overlap)
    resolved = [Path(path).resolve() for path in paths]
    if not resolved:
        raise ValueError("Chưa có sách để lập chỉ mục.")
    unique: list[Path] = []
    seen: set[str] = set()
    for path in resolved:
        identity = os.path.normcase(str(path))
        if identity not in seen:
            seen.add(identity)
            unique.append(path)
    if len(unique) > MAX_STORE_FILES:
        raise ValueError(f"Có {len(unique)} sách, vượt giới hạn {MAX_STORE_FILES} file mỗi vector store; "
                         "hãy chia nhỏ bộ sách.")
    for path in unique:
        if not path.is_file() or path.suffix.lower() != ".md":
            raise ValueError("Sách phải là file Markdown đang tồn tại.")
    entries = [{"path": path, "book_sha256": common.file_sha256(path),
                "chunk": chunk, "overlap": overlap} for path in unique]
    fingerprint = _store_fingerprint(entries)
    registry_path = _registry_path()
    registry = _read_json(registry_path)
    key = f"shared:{fingerprint}"
    stored = registry.get(key)
    reused = (_reuse_store(client, stored, entries, chunk, overlap, max_wait_seconds)
              if isinstance(stored, dict) else None)
    store_id = str(reused["vector_store_id"]) if reused else ""
    files: dict[str, str] = dict(reused["files"]) if reused else {}
    existing_total = int(reused["total"]) if reused else 0
    missing = [item for item in entries if item["book_sha256"] not in files]
    if existing_total + len(missing) > MAX_STORE_FILES:
        raise ValueError(f"Vector store dùng chung sẽ có {existing_total + len(missing)} file, "
                         f"vượt giới hạn {MAX_STORE_FILES}; hãy chia nhỏ bộ sách.")
    created = not store_id
    if created:
        name = "exam-gpt: " + ", ".join(path.name for path in unique[:3])
        if len(unique) > 3:
            name += f" +{len(unique) - 3}"
        store = client.vector_stores.create(name=name[:200], expires_after=_EXPIRES_AFTER)
        store_id = str(_field(store, "id") or "")
        if not store_id:
            raise RuntimeError("OpenAI không trả về ID vector store.")
        files = {}
    strategy = {"type": "static", "static": {"max_chunk_size_tokens": chunk,
                                              "chunk_overlap_tokens": overlap}}
    uploaded_ids: list[str] = []
    try:
        for item in missing:
            path = item["path"]
            with path.open("rb") as stream:
                uploaded = client.vector_stores.files.upload_and_poll(
                    vector_store_id=store_id, file=stream, chunking_strategy=strategy,
                    attributes={"book_sha256": item["book_sha256"], "book_name": path.name[:512]},
                    max_wait_seconds=max_wait_seconds,
                )
            file_id = str(_field(uploaded, "id") or "")
            if _field(uploaded, "status") != "completed" or not file_id:
                raise RuntimeError("File sách chưa hoàn tất lập chỉ mục.")
            files[item["book_sha256"]] = file_id
            uploaded_ids.append(file_id)
            _verify_ready(client, store_id, file_id, chunk, overlap,
                          max_wait_seconds=max_wait_seconds)
    except Exception:
        _cleanup_uploads(client, store_id, uploaded_ids, created)
        raise
    expires_at = None
    try:
        refreshed = client.vector_stores.retrieve(store_id)
        expires_at = _field(refreshed, "expires_at", None)
    except Exception:  # noqa: BLE001 - không lấy được hạn thì vẫn dùng được store vừa xác thực
        pass
    now = datetime.now(timezone.utc).isoformat()
    registry[key] = {"schema": 2, "fingerprint": fingerprint, "vector_store_id": store_id,
                     "chunk": chunk, "overlap": overlap, "files": files,
                     "book_sha256": [item["book_sha256"] for item in entries],
                     "created_at": now, "updated_at": now,
                     "expires_after": dict(_EXPIRES_AFTER), "expires_at": expires_at}
    write_json(registry_path, registry, reason="đăng ký vector store dùng chung cho bộ sách")
    result = []
    for item in entries:
        file_id = files.get(item["book_sha256"])
        if not file_id:
            raise RuntimeError(f"Thiếu file chỉ mục cho sách {item['path'].name}.")
        result.append(BookStore(item["path"], item["book_sha256"], store_id, file_id, chunk, overlap))
    return result


def ensure_store(client: Any, book_path: Path, chunk: int = 500, overlap: int = 100,
                 *, max_wait_seconds: float = 300.0) -> BookStore:
    """Tương thích cũ: lập chỉ mục một sách qua cơ chế vector store chung."""
    return ensure_stores(client, [book_path], chunk, overlap,
                         max_wait_seconds=max_wait_seconds)[0]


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
    payload["store"] = {"vector_store_id": books[0].vector_store_id,
                        "fingerprint": _store_fingerprint(
                            [{"book_sha256": book.sha256, "chunk": book.chunk,
                              "overlap": book.overlap} for book in books]),
                        "chunk": books[0].chunk, "overlap": books[0].overlap,
                        "expires_after": dict(_EXPIRES_AFTER),
                        "files": {book.sha256: book.file_id for book in books}}
    path = _config_path(Path(source).resolve())
    existing = _read_json(path)
    old_entries = existing.get("books") if isinstance(existing.get("books"), list) else [existing]
    fields = ("vector_store_id", "file_id", "book_path", "book_sha256", "chunk", "overlap")
    if len(old_entries) == len(entries) and all(
        isinstance(old, dict) and all(old.get(field) == new.get(field) for field in fields)
        for old, new in zip(old_entries, entries)
    ) and existing.get("store") == payload["store"]:
        return
    write_json(path, payload, reason="lưu lựa chọn sách cho đề")
