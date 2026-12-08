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
    monkeypatch.setattr(books.common, "prompt_dropped_paths", lambda *args: None)
    assert books.select_books(exam, None, yes=False, interactive=True) == [first]


class FakeFiles:
    def __init__(self):
        self.uploads = []
        self.status = "completed"
        self.strategy = None
    def upload_and_poll(self, **kwargs):
        self.uploads.append(kwargs["file"].read())
        self.strategy = kwargs["chunking_strategy"]
        return SimpleNamespace(id=f"file-{len(self.uploads)}", status=self.status)
    def retrieve(self, file_id, *, vector_store_id):
        return SimpleNamespace(status=self.status, chunking_strategy=self.strategy)


class FakeStores:
    def __init__(self):
        self.files = FakeFiles()
        self.creates = []
        self.status = "completed"
    def create(self, **kwargs):
        self.creates.append(kwargs)
        return SimpleNamespace(id=f"store-{len(self.creates)}")
    def retrieve(self, store_id):
        return SimpleNamespace(status=self.status)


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
