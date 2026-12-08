import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from src.llm.exam_gpt import batch, books, config, retrieval, selftest, solve
from src.llm.exam_gpt.preprocess import QuestionItem


def _setup(monkeypatch, tmp_path):
    monkeypatch.setattr(books.common, "ROOT_DIR", tmp_path)
    book_path = tmp_path / "sách.md"
    book_path.write_text("# Tim\nTim bơm máu đi khắp cơ thể.", encoding="utf-8")
    store = books.BookStore(book_path, "hash", "vs-test", "file-test", 500, 100)
    settings = replace(config.load_settings(), model="fake-model", short_per_request=1, file_search_results=5)
    items = []
    for number in (1, 2):
        q = QuestionItem(id=f"Q{number}", q_num=str(number), stem="Tim bơm máu ở đâu?",
                         options=["A. Tâm thất trái", "B. Tâm thất phải", "C. Tĩnh mạch chủ", "D. Mao mạch phổi"])
        items.append(solve.PreparedQuestion(q, 4, "short", [retrieval.Passage("Tim bơm máu đi khắp cơ thể.", str(book_path), 0.9)]))
    requests = solve.make_requests(items, settings, "calc_only")
    return store, settings, requests


def _row(custom_id, request):
    item = request.questions[0]
    result = {"id": item.question.id, "answer": "A", "explanation": "Giải thích", "hint": "Gợi ý",
              "formula_work": None, "source_ids": ["S1"], "quote": "Tim bơm máu đi khắp cơ thể.", "grounded": True}
    return {"custom_id": custom_id, "response": {"status_code": 200, "body": {"status": "completed", "output_text": json.dumps({"results": [result]}, ensure_ascii=False)}}}


def test_batch_resume_does_not_resubmit_and_reversed_output_matches_ids(monkeypatch, tmp_path):
    store, settings, requests = _setup(monkeypatch, tmp_path)
    lines = batch._make_lines("exam", requests)
    output = "\n".join(json.dumps(_row(line["custom_id"], req), ensure_ascii=False)
                       for line, req in reversed(list(zip(lines, requests))))
    uploads, creates = [], []
    state = {"status": "in_progress"}
    class Files:
        def create(self, **kwargs):
            uploads.append(kwargs["file"].read())
            return SimpleNamespace(id="input-file")
        def content(self, file_id):
            return SimpleNamespace(text=output)
    class Batches:
        def create(self, **kwargs):
            creates.append(kwargs)
            return SimpleNamespace(id="batch-1", status="validating")
        def retrieve(self, batch_id):
            return SimpleNamespace(status=state["status"], output_file_id="output" if state["status"] == "completed" else None, error_file_id=None)
    client = SimpleNamespace(files=Files(), batches=Batches())
    path = tmp_path / ".cache" / "exam_gpt" / "exam" / "hash" / "batch_state.json"
    assert batch.run_batch(client, requests, settings, "calc_only", [store], path, "exam", max_wait_seconds=0) is None
    assert batch.pending_ids(path) == {"Q1", "Q2"}
    state["status"] = "completed"
    result = batch.run_batch(client, requests, settings, "calc_only", [store], path, "exam", max_wait_seconds=0)
    assert len(uploads) == len(creates) == 1
    assert result["Q1"]["answer"] == result["Q2"]["answer"] == "A"
    assert batch.pending_ids(path) == set()


def test_expired_batch_retries_only_missing_question(monkeypatch, tmp_path):
    store, settings, requests = _setup(monkeypatch, tmp_path)
    lines = batch._make_lines("exam", requests)
    output = json.dumps(_row(lines[0]["custom_id"], requests[0]), ensure_ascii=False)
    sync_calls = []
    class Files:
        def create(self, **kwargs):
            return SimpleNamespace(id="input")
        def content(self, file_id):
            return SimpleNamespace(text=output if file_id == "output" else json.dumps({"custom_id": lines[1]["custom_id"], "error": "expired"}))
    class Batches:
        def create(self, **kwargs):
            return SimpleNamespace(id="batch", status="validating")
        def retrieve(self, batch_id):
            return SimpleNamespace(status="expired", output_file_id="output", error_file_id="errors")
    def respond(**kwargs):
        sync_calls.append(1)
        return SimpleNamespace(**_row(lines[1]["custom_id"], requests[1])["response"]["body"])
    client = SimpleNamespace(files=Files(), batches=Batches(), responses=SimpleNamespace(create=respond))
    path = tmp_path / "batch_state.json"
    result = batch.run_batch(client, requests, settings, "calc_only", [store], path, "exam", max_wait_seconds=0)
    assert set(result) == {"Q1", "Q2"}
    assert len(sync_calls) == 1


def test_unknown_batch_submission_never_submits_twice(monkeypatch, tmp_path):
    store, settings, requests = _setup(monkeypatch, tmp_path)
    submits = []
    class Batches:
        def create(self, **kwargs):
            submits.append(1)
            raise TimeoutError()
    client = SimpleNamespace(files=SimpleNamespace(create=lambda **kwargs: SimpleNamespace(id="input")), batches=Batches())
    path = tmp_path / "state.json"
    with pytest.raises(TimeoutError):
        batch.run_batch(client, requests, settings, "calc_only", [store], path, "exam", max_wait_seconds=0)
    with pytest.raises(ValueError, match="có thể đã được gửi"):
        batch.run_batch(client, requests, settings, "calc_only", [store], path, "exam", max_wait_seconds=0)
    assert len(submits) == 1


def test_selftest_mock_checks_search_and_cleans_resources(monkeypatch, tmp_path):
    _, settings, _ = _setup(monkeypatch, tmp_path)
    monkeypatch.setattr(selftest, "_verify_ready", lambda *args: None)
    deleted = []
    response = {"status": "completed", "output": [{"type": "file_search_call"},
                {"type": "message", "content": [{"type": "output_text", "text": json.dumps({"answer": "Bơm máu", "quote": "Tim bơm máu đi khắp cơ thể."}, ensure_ascii=False)}]}],
                "usage": {"input_tokens": 2, "output_tokens": 3}}
    output = "\n".join(json.dumps({"custom_id": f"selftest-{i}", "response": {"status_code": 200, "body": response}}, ensure_ascii=False) for i in (1, 2))
    class Files:
        def create(self, **kwargs):
            return SimpleNamespace(id="input")
        def content(self, file_id):
            return SimpleNamespace(text=output)
        def delete(self, file_id):
            deleted.append(file_id)
    class Stores:
        files = SimpleNamespace(upload_and_poll=lambda **kwargs: SimpleNamespace(id="book", status="completed"))
        def create(self, **kwargs):
            return SimpleNamespace(id="store")
        def delete(self, store_id):
            deleted.append(store_id)
    class Batches:
        def create(self, **kwargs):
            return SimpleNamespace(id="batch")
        def retrieve(self, batch_id):
            return SimpleNamespace(status="completed", output_file_id="output", error_file_id=None)
    client = SimpleNamespace(files=Files(), vector_stores=Stores(), batches=Batches(),
                             responses=SimpleNamespace(create=lambda **kwargs: response))
    assert selftest.run_selftest(settings, client=client, max_wait_seconds=0) == 0
    assert set(deleted) == {"store", "book", "input", "output"}
