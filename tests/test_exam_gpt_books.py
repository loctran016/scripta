import json
from types import SimpleNamespace

import pytest

from src.llm.exam_gpt import books


@pytest.fixture
def layout(monkeypatch, tmp_path):
    root = tmp_path / "repo"
    exams = root / "workspace" / "de_thi"
    group = exams / "Nội Tiết"
    group.mkdir(parents=True)
    exam = group / "đề.pdf"
    exam.write_bytes(b"test")
    first = root / "sách 1.md"
    second = root / "sách 2.md"
    first.write_text("Sách một", encoding="utf-8")
    second.write_text("Sách hai", encoding="utf-8")
    monkeypatch.setattr(books.common, "ROOT_DIR", root)
    monkeypatch.setattr(books.common, "DE_THI_DIR", exams)
    return root, exams, group, exam, first, second


def _save(path, book):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"book_path": str(book)}, ensure_ascii=False), encoding="utf-8")


def test_book_priority_file_then_nearest_directory_then_explicit(layout):
    root, exams, group, exam, first, second = layout
    _save(exams / ".vectorstore.json", first)
    assert books.select_books(exam, None, yes=True, interactive=False) == [first]
    _save(group / ".vectorstore.json", second)
    assert books.select_books(exam, None, yes=True, interactive=False) == [second]
    _save(books._file_config_path(exam), first)
    assert books.select_books(exam, None, yes=True, interactive=False) == [first]
    assert books.select_books(exam, [str(second)], yes=True, interactive=False) == [second]


def test_enter_keeps_book_and_noninteractive_without_book_stops(layout, monkeypatch):
    _, _, group, exam, first, _ = layout
    with pytest.raises(ValueError, match="--book"):
        books.select_books(exam, None, yes=True, interactive=False)
    _save(group / ".vectorstore.json", first)
    monkeypatch.setattr("builtins.input", lambda *_: "")
    assert books.select_books(exam, None, yes=False, interactive=True) == [first]


def test_enter_without_saved_book_requires_selection(layout, monkeypatch):
    _, _, _, exam, _, _ = layout
    monkeypatch.setattr("builtins.input", lambda *_: "")
    with pytest.raises(ValueError, match="Chưa có sách"):
        books.select_books(exam, None, yes=False, interactive=True)


def test_interactive_book_selection_accepts_dropped_files(layout, monkeypatch, capsys):
    _, _, _, exam, first, second = layout
    inputs = iter([str(first), str(second), ""])
    monkeypatch.setattr("builtins.input", lambda *_: next(inputs))
    selected = books.select_books(exam, None, yes=False, interactive=True)
    assert selected == [first, second]
    output = capsys.readouterr().out
    assert "Đã chọn: sách 1.md" in output and "Đã chọn: sách 2.md" in output


def test_pending_selection_is_saved_before_upload(layout):
    root, _, group, _, first, second = layout
    books.save_pending_selection(group, [first, second])
    saved = json.loads((group / ".vectorstore.json").read_text(encoding="utf-8"))
    assert [entry["book_path"] for entry in saved["books"]] == [str(first.resolve()), str(second.resolve())]
    assert all(entry["vector_store_id"] is None for entry in saved["books"])


class FakeFiles:
    def __init__(self):
        self.uploads = []
        self.status = "completed"
        self.strategy = None
        self.deleted = []
        self.listed = []
        self.page_calls = []
        self.page_sizes = []
    def upload_and_poll(self, **kwargs):
        self.uploads.append(kwargs["file"].read())
        self.strategy = kwargs["chunking_strategy"]
        file_id = f"file-{len(self.uploads)}"
        self.listed.append(SimpleNamespace(id=file_id, status=self.status,
                                           attributes=kwargs.get("attributes", {})))
        return SimpleNamespace(id=file_id, status=self.status)
    def retrieve(self, file_id, *, vector_store_id):
        return SimpleNamespace(status=self.status, chunking_strategy=self.strategy)
    def list(self, *, vector_store_id, limit=100, after=None):
        self.page_calls.append((after, limit))
        start = 0
        if after is not None:
            start = next(index for index, row in enumerate(self.listed) if row.id == after) + 1
        rows = self.listed[start:start + limit]
        self.page_sizes.append(len(rows))
        return SimpleNamespace(data=rows, has_more=start + len(rows) < len(self.listed))
    def delete(self, file_id, *, vector_store_id):
        self.deleted.append((file_id, vector_store_id))


class FakeStores:
    def __init__(self):
        self.files = FakeFiles()
        self.creates = []
        self.status = "completed"
        self.deleted = []
    def create(self, **kwargs):
        self.creates.append(kwargs)
        return SimpleNamespace(id=f"store-{len(self.creates)}")
    def retrieve(self, store_id):
        return SimpleNamespace(status=self.status)
    def delete(self, store_id):
        self.deleted.append(store_id)


def test_same_content_reuses_store_but_chunk_change_uploads(layout):
    _, _, _, _, first, second = layout
    second.write_bytes(first.read_bytes())
    stores = FakeStores()
    client = SimpleNamespace(vector_stores=stores)
    first_result = books.ensure_store(client, first)
    second_result = books.ensure_store(client, second)
    assert first_result.vector_store_id == second_result.vector_store_id
    assert len(stores.files.uploads) == 1
    assert stores.files.strategy == {"type": "static", "static": {"max_chunk_size_tokens": 500, "chunk_overlap_tokens": 100}}
    books.ensure_store(client, second, 600, 100)
    assert len(stores.files.uploads) == 2


def test_unready_store_stops_without_registry(layout):
    _, _, _, _, first, _ = layout
    stores = FakeStores()
    stores.status = "in_progress"
    with pytest.raises(RuntimeError, match="chưa sẵn sàng"):
        books.ensure_store(SimpleNamespace(vector_stores=stores), first, max_wait_seconds=0)
    assert not books._registry_path().exists()


def test_chunk_strategy_is_checked_after_upload(layout):
    _, _, _, _, first, _ = layout
    stores = FakeStores()
    stores.files.retrieve = lambda *args, **kwargs: SimpleNamespace(status="completed", chunking_strategy={"type": "auto"})
    with pytest.raises(RuntimeError, match="Chunking"):
        books.ensure_store(SimpleNamespace(vector_stores=stores), first)


def test_failed_new_store_cleans_up_store_and_file(layout):
    _, _, _, _, first, _ = layout
    stores = FakeStores()
    stores.files.retrieve = lambda *args, **kwargs: SimpleNamespace(
        status="completed", chunking_strategy={"type": "auto"})
    global_files = SimpleNamespace(deleted=[], delete=lambda file_id: global_files.deleted.append(file_id))
    client = SimpleNamespace(vector_stores=stores, files=global_files)
    with pytest.raises(RuntimeError, match="Chunking"):
        books.ensure_store(client, first)
    assert stores.deleted == ["store-1"]
    assert stores.files.deleted == [("file-1", "store-1")]
    assert global_files.deleted == ["file-1"]


def test_cleanup_failures_warn_without_replacing_upload_error(layout, capsys):
    _, _, _, _, first, _ = layout
    stores = FakeStores()
    def failed_upload(**kwargs):
        raise RuntimeError("lỗi upload gốc")
    stores.files.upload_and_poll = failed_upload
    stores.files.list = lambda **kwargs: SimpleNamespace(data=[SimpleNamespace(id="orphan")])
    stores.files.delete = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("delete"))
    stores.delete = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("delete"))
    global_files = SimpleNamespace(delete=lambda *a, **k: (_ for _ in ()).throw(RuntimeError("delete")))
    with pytest.raises(RuntimeError, match="lỗi upload gốc"):
        books.ensure_store(SimpleNamespace(vector_stores=stores, files=global_files), first)
    assert "Cảnh báo" in capsys.readouterr().out


def _shared_key(digest):
    return f"shared:{books._store_fingerprint([{'book_sha256': digest, 'chunk': 500, 'overlap': 100}])}"


def test_missing_registry_store_is_removed_then_reuploaded(layout, monkeypatch):
    _, _, _, _, first, _ = layout
    stores = FakeStores()
    registry_path = books._registry_path()
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    digest = books.common.file_sha256(first)
    registry_path.write_text(json.dumps({_shared_key(digest): {
        "schema": 2, "vector_store_id": "missing", "chunk": 500, "overlap": 100,
        "files": {digest: "missing-file"}, "book_sha256": [digest]}}), encoding="utf-8")

    class MissingError(Exception):
        pass

    monkeypatch.setattr(books, "NotFoundError", MissingError)
    original_retrieve = stores.retrieve

    def retrieve(store_id):
        if store_id == "missing":
            raise MissingError()
        return original_retrieve(store_id)

    stores.retrieve = retrieve
    result = books.ensure_store(SimpleNamespace(vector_stores=stores), first)
    assert result.vector_store_id == "store-1"
    assert len(stores.files.uploads) == 1


def test_expired_registry_entry_is_removed_then_reuploaded(layout):
    _, _, _, _, first, _ = layout
    stores = FakeStores()
    registry_path = books._registry_path()
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    digest = books.common.file_sha256(first)
    registry_path.write_text(json.dumps({_shared_key(digest): {
        "schema": 2, "vector_store_id": "expired", "chunk": 500, "overlap": 100,
        "files": {digest: "expired-file"}, "book_sha256": [digest],
        "expires_at": 1}}), encoding="utf-8")
    result = books.ensure_store(SimpleNamespace(vector_stores=stores), first)
    assert result.vector_store_id == "store-1"
    assert len(stores.files.uploads) == 1
    assert "expired" not in stores.deleted


def test_save_selection_backups_and_logs(layout):
    root, _, group, _, first, _ = layout
    store = books.BookStore(first, "hash", "vs-123", "file-123", 500, 100)
    books.save_selection(group, [store])
    config = group / ".vectorstore.json"
    assert json.loads(config.read_text(encoding="utf-8"))["book_sha256"] == "hash"
    changed = books.BookStore(first, "hash-2", "vs-456", "file-456", 500, 100)
    books.save_selection(group, [changed])
    assert len(list((root / ".cache" / "exam_gpt" / "backups").rglob("*.json"))) == 1
    assert len((root / "docs" / "DATA_CHANGES.md").read_text(encoding="utf-8").splitlines()) == 2


def test_multiple_books_share_one_store_and_order_does_not_matter(layout):
    _, _, _, _, first, second = layout
    stores = FakeStores()
    client = SimpleNamespace(vector_stores=stores)
    first_books = books.ensure_stores(client, [first, second])
    assert {book.vector_store_id for book in first_books} == {"store-1"}
    assert len(stores.creates) == 1 and len(stores.files.uploads) == 2
    assert stores.creates[0]["expires_after"] == {"anchor": "last_active_at", "days": 30}

    reversed_books = books.ensure_stores(client, [second, first])
    assert {book.vector_store_id for book in reversed_books} == {"store-1"}
    assert len(stores.creates) == 1 and len(stores.files.uploads) == 2
    assert [book.path for book in reversed_books] == [second, first]
    assert {book.sha256 for book in reversed_books} == {book.sha256 for book in first_books}


def test_shared_store_file_limit_is_enforced_before_upload(layout, monkeypatch):
    _, _, _, _, first, second = layout
    monkeypatch.setattr(books, "MAX_STORE_FILES", 1)
    stores = FakeStores()
    with pytest.raises(ValueError, match="vượt giới hạn"):
        books.ensure_stores(SimpleNamespace(vector_stores=stores), [first, second])
    assert stores.creates == [] and stores.files.uploads == []


def test_shared_store_upload_attributes_and_reuse(layout):
    _, _, _, _, first, second = layout
    stores = FakeStores()
    captured = []
    original = stores.files.upload_and_poll

    def upload(**kwargs):
        captured.append(kwargs.get("attributes"))
        return original(**kwargs)

    stores.files.upload_and_poll = upload
    client = SimpleNamespace(vector_stores=stores)
    result = books.ensure_stores(client, [first, second])
    assert captured == [{"book_sha256": result[0].sha256, "book_name": first.name},
                        {"book_sha256": result[1].sha256, "book_name": second.name}]
    registry = json.loads(books._registry_path().read_text(encoding="utf-8"))
    entry = next(iter(registry.values()))
    assert entry["schema"] == 2
    assert entry["expires_after"] == {"anchor": "last_active_at", "days": 30}
    assert set(entry["files"]) == {result[0].sha256, result[1].sha256}


def _bulk_books(root, count, prefix):
    paths = []
    for index in range(count):
        path = root / f"{prefix}-{index}.md"
        path.write_text(f"book content {prefix} {index}", encoding="utf-8")
        paths.append(path)
    return paths


def _shared_registry_entry(paths, store_id):
    entries = [{"path": path, "book_sha256": books.common.file_sha256(path),
                "chunk": 500, "overlap": 100} for path in paths]
    return f"shared:{books._store_fingerprint(entries)}", {
        "schema": 2, "vector_store_id": store_id, "chunk": 500, "overlap": 100,
        "files": {}, "book_sha256": [entry["book_sha256"] for entry in entries],
    }


def test_reuse_lists_all_250_files_without_duplicate_uploads(layout):
    root, _, _, _, _, _ = layout
    paths = _bulk_books(root, 250, "existing")
    key, entry = _shared_registry_entry(paths, "store-250")
    stores = FakeStores()
    stores.files.strategy = {"type": "static", "static": {
        "max_chunk_size_tokens": 500, "chunk_overlap_tokens": 100}}
    stores.files.listed = [
        SimpleNamespace(id=f"remote-{index}", status="completed",
                        attributes={"book_sha256": books.common.file_sha256(path)})
        for index, path in enumerate(paths)
    ]
    registry_path = books._registry_path()
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    registry_path.write_text(json.dumps({key: entry}), encoding="utf-8")

    result = books.ensure_stores(SimpleNamespace(vector_stores=stores), paths)

    assert len(result) == 250
    assert stores.files.uploads == []
    assert stores.files.page_sizes == [100, 100, 50]
    assert stores.files.page_calls == [(None, 100), ("remote-99", 100), ("remote-199", 100)]


def test_store_capacity_counts_all_pages_before_upload(layout):
    root, _, _, _, _, _ = layout
    paths = _bulk_books(root, 100, "new")
    key, entry = _shared_registry_entry(paths, "store-450")
    stores = FakeStores()
    stores.files.listed = [
        SimpleNamespace(id=f"existing-{index}", status="completed",
                        attributes={"book_sha256": f"other-{index}"})
        for index in range(450)
    ]
    registry_path = books._registry_path()
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    registry_path.write_text(json.dumps({key: entry}), encoding="utf-8")

    with pytest.raises(ValueError, match="vượt giới hạn 500"):
        books.ensure_stores(SimpleNamespace(vector_stores=stores), paths)

    assert stores.files.uploads == []
    assert stores.creates == []
    assert stores.files.page_sizes == [100, 100, 100, 100, 50]
    assert len(stores.files.page_calls) == 5


def test_store_file_listing_stops_after_safe_page_limit(monkeypatch):
    class RepeatingFiles:
        def list(self, *, vector_store_id, limit, after=None):
            cursor = int(after or 0)
            rows = [SimpleNamespace(id=str(cursor + index + 1)) for index in range(limit)]
            return SimpleNamespace(data=rows, has_more=True)

    monkeypatch.setattr(books, "MAX_STORE_FILE_LIST_PAGES", 2)
    with pytest.raises(RuntimeError, match="2 trang an toàn"):
        books._list_store_files(SimpleNamespace(vector_stores=SimpleNamespace(
            files=RepeatingFiles())), "store-repeating")
