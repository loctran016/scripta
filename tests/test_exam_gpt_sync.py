"""Đồng bộ mọi batch dang dở trước khi hiển thị đề/sách và hỏi tiếp tục."""

import json
from dataclasses import asdict, replace
from types import SimpleNamespace

import pytest

from src.llm.exam_gpt import batch, books, config, pipeline, retrieval, solve
from src.llm.exam_gpt.preprocess import QuestionItem


def _pending_state(root, file_key, status="in_progress"):
    path = root / ".cache" / "exam_gpt" / file_key / ("a" * 64) / "batch_state.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"status": status, "batch_id": "batch-1", "custom_ids": {}}),
                    encoding="utf-8")
    return path


def _resume_outcome():
    return SimpleNamespace(report={"requests": 1, "pass_requests": 1})


def _settings():
    return replace(config.load_settings(), model="fake-model", short_per_request=1, file_search_results=5)


def _row(custom_id, request):
    item = request.questions[0]
    result = {"id": item.question.id, "answer": "A", "explanation": "Giải thích", "hint": "Gợi ý",
              "formula_work": None, "source_ids": ["S1"],
              "quote": "Tim bơm máu đi khắp cơ thể.", "grounded": True}
    return {"custom_id": custom_id,
            "response": {"status_code": 200,
                         "body": {"status": "completed",
                                  "output_text": json.dumps({"results": [result]}, ensure_ascii=False)}}}


def test_sync_all_pending_batches_before_continue_prompt(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(pipeline.common, "ROOT_DIR", tmp_path)
    _pending_state(tmp_path, "workspace_de_thi_A__a.PDF__11111111")
    _pending_state(tmp_path, "workspace_de_thi_B__b.PDF__22222222")
    _pending_state(tmp_path, "workspace_de_thi_C__c.PDF__33333333", status="finished")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setattr(pipeline, "_new_openai_client", lambda: object())
    monkeypatch.setattr(pipeline, "_can_prompt_continue", lambda: True)
    events = []

    def resume(client, state_path, file_key, settings):
        events.append(("resume", file_key))
        return _resume_outcome()

    monkeypatch.setattr(pipeline, "_resume_batch", resume)
    monkeypatch.setattr(pipeline, "_ask_continue_sync",
                        lambda exam, books_label, process: events.append(
                            ("ask", exam, books_label, process)) or True)

    assert pipeline._sync_pending_batches(SimpleNamespace(yes=False), _settings(), can_continue=True)
    assert [event[0] for event in events] == ["resume", "resume", "ask"]
    assert sorted(event[1] for event in events if event[0] == "resume") == [
        "workspace_de_thi_A__a.PDF__11111111", "workspace_de_thi_B__b.PDF__22222222"]
    assert events[-1][3] == "đã lưu hết batch"
    assert "a.PDF" in events[-1][1] and "b.PDF" in events[-1][1]
    assert "ĐỒNG BỘ BATCH" in capsys.readouterr().out


def test_sync_error_stops_before_prompt_and_reports_progress(monkeypatch, tmp_path):
    monkeypatch.setattr(pipeline.common, "ROOT_DIR", tmp_path)
    _pending_state(tmp_path, "workspace_de_thi_A__a.PDF__11111111")
    _pending_state(tmp_path, "workspace_de_thi_B__b.PDF__22222222")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setattr(pipeline, "_new_openai_client", lambda: object())
    asked = []
    monkeypatch.setattr(pipeline, "_ask_continue_sync", lambda *args: asked.append(args) or True)
    calls = []

    def resume(*args):
        calls.append(args)
        if len(calls) == 2:
            raise RuntimeError("lỗi files.content")
        return _resume_outcome()

    monkeypatch.setattr(pipeline, "_resume_batch", resume)

    with pytest.raises(RuntimeError, match="Đã lưu batch 1/2"):
        pipeline._sync_pending_batches(SimpleNamespace(yes=False), _settings(), can_continue=True)
    assert asked == []


def test_no_pending_batches_does_not_prompt_or_create_client(monkeypatch, tmp_path):
    monkeypatch.setattr(pipeline.common, "ROOT_DIR", tmp_path)
    clients, asked = [], []
    monkeypatch.setattr(pipeline, "_new_openai_client", lambda: clients.append(1))
    monkeypatch.setattr(pipeline, "_ask_continue_sync", lambda *args: asked.append(args) or True)

    assert pipeline._sync_pending_batches(SimpleNamespace(yes=False), _settings(), can_continue=True)
    assert clients == [] and asked == []


def test_yes_still_syncs_but_never_prompts(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(pipeline.common, "ROOT_DIR", tmp_path)
    _pending_state(tmp_path, "workspace_de_thi_A__a.PDF__11111111")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setattr(pipeline, "_new_openai_client", lambda: object())
    synced, asked = [], []
    monkeypatch.setattr(pipeline, "_resume_batch", lambda *args: synced.append(args) or _resume_outcome())
    monkeypatch.setattr(pipeline, "_can_prompt_continue", lambda: True)
    monkeypatch.setattr(pipeline, "_ask_continue_sync", lambda *args: asked.append(args) or True)

    assert pipeline._sync_pending_batches(SimpleNamespace(yes=True), _settings(), can_continue=True)
    assert len(synced) == 1 and asked == []
    assert "Process: đã lưu hết batch." in capsys.readouterr().out


@pytest.mark.parametrize(("answer", "expected"), [("y", True), ("", True), ("n", False), ("N", False),
                                                  ("không", False)])
def test_continue_prompt_accepts_yes_and_no(monkeypatch, tmp_path, answer, expected):
    monkeypatch.setattr(pipeline.common, "ROOT_DIR", tmp_path)
    _pending_state(tmp_path, "workspace_de_thi_A__a.PDF__11111111")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setattr(pipeline, "_new_openai_client", lambda: object())
    monkeypatch.setattr(pipeline, "_resume_batch", lambda *args: _resume_outcome())
    monkeypatch.setattr(pipeline, "_can_prompt_continue", lambda: True)
    prompts = []
    monkeypatch.setattr("builtins.input", lambda prompt="": prompts.append(prompt) or answer)

    assert pipeline._sync_pending_batches(SimpleNamespace(yes=False), _settings(),
                                          can_continue=True) is expected
    assert prompts == ["Đề: a.PDF | Sách: không rõ | Process: đã lưu hết batch. "
                       "Bạn có muốn tiếp tục giải đề mới [Y/n]: "]


def test_resume_pending_batch_saves_results_without_resubmitting(monkeypatch, tmp_path):
    monkeypatch.setattr(pipeline.common, "ROOT_DIR", tmp_path)
    book_path = tmp_path / "sách.md"
    book_path.write_text("# Chương Một\nTim bơm máu đi khắp cơ thể.\n", encoding="utf-8")
    book_hash = books.common.file_sha256(book_path)
    book = books.BookStore(book_path, book_hash, "vs-test", "file-test", 500, 100)
    settings = _settings()
    items = [solve.PreparedQuestion(
        QuestionItem(id=f"Q{number}", q_num=str(number), stem="Tim bơm máu ở đâu?",
                     options=["A. Tâm thất trái", "B. Tâm thất phải", "C. Tĩnh mạch chủ", "D. Mao mạch phổi"]),
        4, "short", [retrieval.Passage("Tim bơm máu đi khắp cơ thể.", str(book_path), 0.9)])
        for number in (1, 2)]
    requests = solve.make_requests(items, settings, "calc_only")
    file_key = "exam"
    lines = batch._make_lines(file_key, requests)
    state_path = tmp_path / ".cache" / "exam_gpt" / file_key / ("a" * 64) / "batch_state.json"
    state_path.parent.mkdir(parents=True)
    input_path = state_path.parent / "batch-input.jsonl"
    input_path.write_text("".join(json.dumps(line, ensure_ascii=False) + "\n" for line in lines),
                          encoding="utf-8")
    state_path.write_text(json.dumps({
        "status": "in_progress", "batch_id": "batch-1", "fingerprint": batch._fingerprint(lines),
        "input_path": str(input_path),
        "custom_ids": {line["custom_id"]: [item.question.id for item in request.questions]
                       for line, request in zip(lines, requests)},
        "context": {"books": [book_hash], "settings": asdict(settings), "formula_mode": "calc_only"},
        "sources_meta": {line["custom_id"]: batch._sources_meta({line["custom_id"]: request}, [book])[line["custom_id"]]
                         for line, request in zip(lines, requests)},
    }, ensure_ascii=False), encoding="utf-8")
    (state_path.parent.parent / "vectorstore.json").write_text(json.dumps({
        "book_path": str(book_path), "book_sha256": book_hash, "vector_store_id": "vs-test",
        "file_id": "file-test", "chunk": 500, "overlap": 100,
    }), encoding="utf-8")
    (state_path.parent / "review.json").write_text(json.dumps({
        "questions": {item.question.id: {"items": [asdict(replace(item.question, raw_key="A"))]}
                      for item in items},
    }, ensure_ascii=False), encoding="utf-8")
    output = "\n".join(json.dumps(_row(line["custom_id"], request), ensure_ascii=False)
                       for line, request in zip(lines, requests))
    created = []

    class Files:
        def content(self, file_id):
            return SimpleNamespace(text=output)

    class Batches:
        def retrieve(self, batch_id):
            return SimpleNamespace(status="completed", output_file_id="output", error_file_id=None)

        def create(self, **kwargs):
            created.append(kwargs)

    client = SimpleNamespace(files=Files(), batches=Batches(),
                             responses=SimpleNamespace(create=lambda **kwargs: created.append(kwargs)))
    outcome = batch.resume_pending_batch(client, state_path, file_key, settings)

    assert created == []
    assert outcome.results["Q1"]["status"] == outcome.results["Q2"]["status"] == "verified"
    for item in items:
        cached = solve.result_cache_path(item, [book], settings, "calc_only")
        assert cached.is_file(), cached
        assert json.loads(cached.read_text(encoding="utf-8"))["status"] == "verified"
    assert json.loads(state_path.read_text(encoding="utf-8"))["status"] == "finished"


def test_run_returns_zero_after_user_declines(monkeypatch, tmp_path):
    pdf = tmp_path / "exam.pdf"
    pdf.write_bytes(b"pdf")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setattr(pipeline.common, "resolve_inputs", lambda *args: ([pdf], None))
    monkeypatch.setattr(pipeline, "_scan_inputs", lambda _: [(pdf, pdf)])
    monkeypatch.setattr(pipeline, "_sync_pending_batches", lambda *args, **kwargs: False)
    processed = []
    monkeypatch.setattr(pipeline, "_run_file", lambda *args, **kwargs: processed.append(args) or False)

    args = SimpleNamespace(inputs=[str(pdf)], out=None, book=None, yes=False)
    assert pipeline.run(args, _settings()) == 0
    assert processed == []


def test_run_returns_one_when_sync_fails(monkeypatch, tmp_path, capsys):
    pdf = tmp_path / "exam.pdf"
    pdf.write_bytes(b"pdf")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setattr(pipeline.common, "resolve_inputs", lambda *args: ([pdf], None))
    monkeypatch.setattr(pipeline, "_scan_inputs", lambda _: [(pdf, pdf)])
    monkeypatch.setattr(pipeline, "_sync_pending_batches",
                        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("lỗi files.content")))
    processed = []
    monkeypatch.setattr(pipeline, "_run_file", lambda *args, **kwargs: processed.append(args) or False)

    args = SimpleNamespace(inputs=[str(pdf)], out=None, book=None, yes=False)
    assert pipeline.run(args, _settings()) == 1
    assert processed == []
    assert "lỗi files.content" in capsys.readouterr().out


def test_run_continues_to_new_exam_after_sync(monkeypatch, tmp_path):
    pdf = tmp_path / "exam.pdf"
    pdf.write_bytes(b"pdf")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setattr(pipeline.common, "resolve_inputs", lambda *args: ([pdf], None))
    monkeypatch.setattr(pipeline.common, "resolve_dir", lambda *args: (tmp_path / "out", None))
    monkeypatch.setattr(pipeline, "_scan_inputs", lambda _: [(pdf, pdf)])
    monkeypatch.setattr(pipeline, "_sync_pending_batches", lambda *args, **kwargs: True)
    monkeypatch.setattr(pipeline, "select_books", lambda *args, **kwargs: [])
    processed = []
    monkeypatch.setattr(pipeline, "_run_file",
                        lambda pdf_arg, *args, **kwargs: processed.append(pdf_arg) or False)

    args = SimpleNamespace(inputs=[str(pdf)], out=None, book=None, yes=True)
    assert pipeline.run(args, _settings()) == 0
    assert processed == [pdf]


def test_resume_keeps_polling_until_batch_has_results(monkeypatch, tmp_path):
    calls, outcome = [], _resume_outcome()

    def resume(*args):
        calls.append(args)
        return None if len(calls) == 1 else outcome

    monkeypatch.setattr(pipeline, "resume_pending_batch", resume)
    assert pipeline._resume_batch(object(), tmp_path / "batch_state.json", "exam", _settings()) is outcome
    assert len(calls) == 2
