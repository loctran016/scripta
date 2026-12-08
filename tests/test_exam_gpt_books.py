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
    def upload_and_poll(self, **kwargs):
        self.uploads.append(kwargs["file"].read())
        self.strategy = kwargs["chunking_strategy"]
        return SimpleNamespace(id=f"file-{len(self.uploads)}", status=self.status)
    def retrieve(self, file_id, *, vector_store_id):
        return SimpleNamespace(status=self.status, chunking_strategy=self.strategy)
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


def test_missing_registry_store_is_removed_then_reuploaded(layout, monkeypatch):
    _, _, _, _, first, _ = layout
    stores = FakeStores()
    registry_path = books._registry_path()
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    digest = books.common.file_sha256(first)
    registry_path.write_text(json.dumps({f"{digest}:500:100": {
        "vector_store_id": "missing", "file_id": "missing-file"}}), encoding="utf-8")
    class MissingError(Exception):
        pass
    monkeypatch.setattr(books, "NotFoundError", MissingError)
    calls = []
    def verify(*a, **k):
        calls.append(1)
        if len(calls) == 1:
            raise MissingError()
    monkeypatch.setattr(books, "_verify_ready", verify)
    result = books.ensure_store(SimpleNamespace(vector_stores=stores), first)
    assert result.vector_store_id == "store-1"
    assert len(stores.files.uploads) == 1


def test_expired_registry_entry_is_removed_then_reuploaded(layout, monkeypatch):
    _, _, _, _, first, _ = layout
    stores = FakeStores()
    registry_path = books._registry_path()
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    digest = books.common.file_sha256(first)
    registry_path.write_text(json.dumps({f"{digest}:500:100": {
        "vector_store_id": "expired", "file_id": "expired-file"}}), encoding="utf-8")
    calls = []
    def verify(*args, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("Vector store chưa sẵn sàng (trạng thái: expired).")
    monkeypatch.setattr(books, "_verify_ready", verify)
    result = books.ensure_store(SimpleNamespace(vector_stores=stores), first)
    assert result.vector_store_id == "store-1"
    assert len(calls) == 2 and len(stores.files.uploads) == 1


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
