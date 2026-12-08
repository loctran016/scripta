import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from src.llm.exam_gpt import books, config, events, export, pipeline, retrieval, solve
from src.llm.exam_gpt.preprocess import QuestionItem


@pytest.fixture
def context(monkeypatch, tmp_path):
    monkeypatch.setattr(books.common, "ROOT_DIR", tmp_path)
    path = tmp_path / "sách.md"
    path.write_text("# Chương Một\nTim bơm máu đi khắp cơ thể.\n", encoding="utf-8")
    store = books.BookStore(path, "book-hash", "vs-test", "file-test", 500, 100)
    settings = replace(config.load_settings(), model="fake-model", reasoning_short="low", reasoning_long="medium",
                       short_per_request=2, long_per_request=1, file_search_results=5)
    return tmp_path, store, settings


def _item(id, group=4, kind="short", raw_key=None, path=None):
    q = QuestionItem(id=id, q_num=id[1:], stem="Tim bơm máu ở đâu?", raw_key=raw_key,
                     options=["A. Tâm thất trái", "B. Tâm thất phải", "C. Tĩnh mạch chủ", "D. Mao mạch phổi"])
    passages = [retrieval.Passage("Tim bơm máu đi khắp cơ thể.", str(path), 0.9)] if path else []
    return solve.PreparedQuestion(q, group, kind, passages)


def _response(req, answer="A", quote="Tim bơm máu đi khắp cơ thể."):
    rows = [{"id": item.question.id, "answer": answer, "explanation": "Giải thích.", "hint": "Gợi ý.",
             "formula_work": None, "source_ids": sorted(req.allowed[item.question.id]),
             "quote": quote, "grounded": True} for item in req.questions]
    return SimpleNamespace(status="completed", output_text=json.dumps({"results": rows}, ensure_ascii=False))


def test_grouping_and_reasoning(context):
    _, book, settings = context
    items = [_item("Q1", path=book.path), _item("Q2", path=book.path),
             _item("Q3", kind="long", group=7, path=book.path), _item("Q4", group=6, path=book.path)]
    requests = solve.make_requests(items, settings, "calc_only")
    assert [len(r.questions) for r in requests] == [2, 1, 1]
    assert [r.body["reasoning"]["effort"] for r in requests] == ["low", "low", "medium"]
    assert len(requests[0].sources) == 1
    assert "legacy_key" not in json.dumps(requests[0].body)
    assert requests[0].body["text"]["format"]["strict"] is True


def test_response_ids_and_quote_grounding(context):
    _, book, settings = context
    req = solve.make_requests([_item("Q1", raw_key="A", path=book.path), _item("Q2", raw_key="B", path=book.path)], settings, "calc_only")[0]
    parsed = solve.parse_response(req, _response(req), "calc_only")
    assert parsed["Q1"]["status"] == "verified"
    assert parsed["Q2"]["status"] == "conflict"
    assert parsed["Q1"]["note_ref"] == "sách.md > Chương Một"
    wrong_quote = solve.parse_response(req, _response(req, quote="Đoạn bịa ra"), "calc_only")
    assert wrong_quote["Q1"]["textbook_excerpt"] is None
    response = _response(req)
    data = json.loads(response.output_text)
    data["results"][1]["id"] = "Q1"
    response.output_text = json.dumps(data)
    with pytest.raises(ValueError, match="trùng"):
        solve.parse_response(req, response, "calc_only")
    data["results"] = data["results"][:1]
    response.output_text = json.dumps(data)
    with pytest.raises(ValueError, match="thiếu"):
        solve.parse_response(req, response, "calc_only")


def test_malformed_response_retries_then_splits(context):
    _, book, settings = context
    req = solve.make_requests([_item("Q1", path=book.path), _item("Q2", path=book.path)], settings, "calc_only")[0]
    calls = []
    class Responses:
        def create(self, **body):
            payload = json.loads(body["input"][1]["content"][0]["text"])
            ids = [q["id"] for q in payload["questions"]]
            calls.append(ids)
            if len(ids) > 1:
                return SimpleNamespace(status="completed", output_text="{")
            single = solve.make_requests([next(x for x in req.questions if x.question.id == ids[0])], settings, "calc_only")[0]
            return _response(single)
    results = solve.solve_sync(SimpleNamespace(responses=Responses()), [req], settings, "calc_only", [book])
    assert calls == [["Q1", "Q2"]] * 3 + [["Q1"], ["Q2"]]
    assert set(results) == {"Q1", "Q2"}


def test_cache_reuses_question_across_exams_and_recomputes_status(context):
    _, book, settings = context
    first = _item("Q1", raw_key="A", path=book.path)
    req = solve.make_requests([first], settings, "calc_only")[0]
    client = SimpleNamespace(responses=SimpleNamespace(create=lambda **_: _response(req)))
    solve.solve_sync(client, [req], settings, "calc_only", [book])
    another = _item("Q9", raw_key="B", path=book.path)
    assert solve.result_cache_path(first, [book], settings, "calc_only") == solve.result_cache_path(another, [book], settings, "calc_only")
    assert solve.load_result(another, [book], settings, "calc_only")["status"] == "conflict"


def test_search_is_per_question_cached_and_uses_store_settings(context):
    _, book, _ = context
    calls = []
    def search(store_id, **kwargs):
        calls.append((store_id, kwargs))
        return SimpleNamespace(data=[SimpleNamespace(score=0.9, content=[SimpleNamespace(text="Tim bơm máu")])])
    client = SimpleNamespace(vector_stores=SimpleNamespace(search=search))
    q = _item("Q1").question
    assert retrieval.search_question(client, q, [book], 5) == retrieval.search_question(client, q, [book], 5)
    assert len(calls) == 1
    assert calls[0][1]["rewrite_query"] is False and calls[0][1]["max_num_results"] == 5


def test_export_golden_keys_status_manifest_and_backup(context):
    root, book, settings = context
    q1, q2 = _item("Q1", raw_key="A", path=book.path), _item("Q2", raw_key="B", path=book.path)
    req = solve.make_requests([q1, q2], settings, "calc_only")[0]
    results = solve.parse_response(req, _response(req), "calc_only")
    out = root / "output"
    path = export._export_exam(root / "Y22-90.pdf", out, "tim-mach", "Tim mạch", [q1.question, q2.question], results)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert list(data) == ["exam_id", "cohort", "subject", "subject_label", "title", "default_time_sec", "question_count", "questions"]
    assert list(data["questions"][0]) == ["id", "exam_id", "cohort", "num", "group_id", "group_name", "stem", "options", "answer", "status", "legacy_key", "student_note", "hint", "formula_work", "explanation", "textbook_excerpt", "note_ref", "image"]
    assert [q["status"] for q in data["questions"]] == ["verified", "conflict"]
    manifest = json.loads((out / "exams-manifest.json").read_text(encoding="utf-8"))
    assert manifest["subjects"][0]["exams"][0]["needs_review"] == ["Y22-90_Q2"]
    export._export_exam(root / "Y22-90.pdf", out, "tim-mach", "Tim mạch", [q1.question, q2.question], results)
    assert len(list((root / ".cache" / "exam_gpt" / "backups").rglob("*.json"))) == 3


def test_validation_failure_writes_no_output(context):
    root, book, settings = context
    item = _item("Q1", path=book.path)
    item.question.options = ["A. Tâm thất trái"]
    req = solve.make_requests([item], settings, "calc_only")[0]
    row = {"group_id": 4, "answer": None, "status": "error", "explanation": "Thiếu phương án."}
    out = root / "output"
    with pytest.raises(ValueError, match="Không xuất"):
        export._export_exam(root / "exam.pdf", out, "tim-mach", "Tim mạch", [item.question], {"Q1": row})
    assert not out.exists()


def test_event_redacts_api_key(monkeypatch, context):
    root, _, _ = context
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret-value")
    events.log_event("exam", "solve", "error", message="lỗi sk-secret-value", api_key="sk-secret-value")
    assert "sk-secret-value" not in (root / "logs" / "exam.events.jsonl").read_text(encoding="utf-8")


@pytest.mark.parametrize("name,slug,label", [("Nội Tiết", "noi-tiet", "Nội Tiết"), ("Đái tháo đường", "dai-thao-duong", "Đái tháo đường"), ("Tim mạch", "tim-mach", "Tim mạch"), ("noi-tiet", "noi-tiet", "Noi Tiet")])
def test_explicit_subject_normalizes_but_preserves_display(context, name, slug, label):
    root, _, _ = context
    assert pipeline._subject(root / "exam.pdf", name) == (slug, label)


def test_retry_failed_sends_only_failed_question(monkeypatch, context):
    root, book, settings = context
    exam = root / "exam.pdf"
    exam.write_bytes(b"not a real pdf")
    subject_dir = root / "output" / "tim-mach"
    subject_dir.mkdir(parents=True)
    (subject_dir / "exam.json").write_text(json.dumps({"questions": [
        {"id": "exam_Q1", "status": "verified", "answer": "A"},
        {"id": "exam_Q2", "status": "error", "answer": None},
    ]}), encoding="utf-8")
    q1, q2 = _item("Q1", path=book.path), _item("Q2", path=book.path)
    monkeypatch.setattr(pipeline, "ensure_ocr", lambda path: path)
    monkeypatch.setattr(pipeline, "_subject", lambda *args: ("tim-mach", "Tim mạch"))
    monkeypatch.setattr(pipeline, "preprocess_pdf", lambda *args, **kwargs: [q1.question, q2.question])
    monkeypatch.setattr(pipeline, "select_books", lambda *args, **kwargs: [book.path])
    monkeypatch.setattr(pipeline, "ensure_store", lambda *args: book)
    monkeypatch.setattr(pipeline, "save_selection", lambda *args: None)
    monkeypatch.setattr(pipeline, "log_event", lambda *args, **kwargs: None)
    monkeypatch.setattr(pipeline, "search_question", lambda *args, **kwargs: q2.passages)
    monkeypatch.setattr(pipeline, "ExamFileLogger", lambda *args: SimpleNamespace(write=lambda *a: None, finish=lambda *a: None))
    captured = {}
    def fake_export(pdf, out, subject, label, questions, results, preserved, allow_slug_label=False):
        captured.update(results=results, preserved=preserved)
        return subject_dir / "exam.json"
    monkeypatch.setattr(pipeline, "_export_exam", fake_export)
    calls = []
    def respond(**body):
        ids = [q["id"] for q in json.loads(body["input"][1]["content"][0]["text"])["questions"]]
        calls.extend(ids)
        request = solve.make_requests([q2], settings, "calc_only")[0]
        return _response(request)
    client = SimpleNamespace(responses=SimpleNamespace(create=respond))
    args = SimpleNamespace(subject="Tim mạch", no_ai_review=True, force=False, retry_failed=True,
                           book=[str(book.path)], yes=True, formula_mode="calc_only", dry_run=False, mode="sync")
    pipeline._run_file(exam, exam, root / "output", args, settings, client)
    assert calls == ["Q2"]
    assert set(captured["results"]) == {"Q2"}
    assert list(captured["preserved"]) == ["exam_Q1"]


def test_sync_error_is_not_cached(context):
    _, book, settings = context
    item = _item("Q1", path=book.path)
    req = solve.make_requests([item], settings, "calc_only")[0]
    client = SimpleNamespace(responses=SimpleNamespace(create=lambda **_: SimpleNamespace(status="completed", output_text="{")))
    result = solve.solve_sync(client, [req], settings, "calc_only", [book])
    assert result["Q1"]["status"] == "error" and result["Q1"]["answer"] is None
    assert not solve.result_cache_path(item, [book], settings, "calc_only").exists()


def test_slug_label_is_allowed_only_for_explicit_slug(context):
    root, book, settings = context
    item = _item("Q1", path=book.path)
    req = solve.make_requests([item], settings, "calc_only")[0]
    result = solve.parse_response(req, _response(req), "calc_only")
    with pytest.raises(ValueError, match="Không xuất"):
        export._export_exam(root / "exam.pdf", root / "blocked", "noi-tiet", "Noi Tiet", [item.question], result)
    path = export._export_exam(root / "exam.pdf", root / "allowed", "noi-tiet", "Noi Tiet", [item.question], result, allow_slug_label=True)
    assert path.exists()
    assert pipeline._allows_slug_label(root / "exam.pdf", "noi-tiet")
    assert not pipeline._allows_slug_label(root / "exam.pdf", "Nội Tiết")


def test_warns_when_exam_contains_duplicate_question(context, capsys):
    root, _, _ = context
    question = _item("Q1").question
    bank = {"questions": [{"exam_id": "Y22-70", "stem": question.stem,
                           "options": export._options(question.options)}]}
    path = root / "bank.json"
    path.write_text(json.dumps(bank, ensure_ascii=False), encoding="utf-8")
    pipeline._warn_duplicates(path, "Y22-90", [question])
    assert "Y22-70" in capsys.readouterr().out


def test_scan_skips_dotfiles_and_hidden_directories(context):
    root, _, _ = context
    folder = root / "exams"
    folder.mkdir()
    (folder / "visible.PDF").write_bytes(b"")
    (folder / ".hidden.pdf").write_bytes(b"")
    (folder / ".private").mkdir()
    (folder / ".private" / "hidden.pdf").write_bytes(b"")
    (folder / "nested").mkdir()
    (folder / "nested" / "exam.pdf").write_bytes(b"")
    assert pipeline._scan_inputs([folder]) == [(folder / "visible.PDF", folder), (folder / "nested" / "exam.pdf", folder / "nested")]


def test_retry_preserves_old_question_without_validating_it(monkeypatch, context):
    root, book, settings = context
    first, second = _item("Q1", path=book.path), _item("Q2", path=book.path)
    old = {"id": "exam_Q1", "status": "verified", "stem": "  Nội dung cũ  ",
           "options": [{"key": "A", "text": "x"}], "textbook_excerpt": None,
           "group_id": 4, "custom_old_field": "giữ nguyên"}
    req = solve.make_requests([second], settings, "calc_only")[0]
    results = solve.parse_response(req, _response(req), "calc_only")
    checked = []
    monkeypatch.setattr(export, "validate_exam_data", lambda data, **kwargs: checked.extend(data["questions"]) or [])
    path = export._export_exam(root / "exam.pdf", root / "out", "tim-mach", "Tim mạch",
                               [first.question, second.question], results, preserved={"exam_Q1": old})
    result = json.loads(path.read_text(encoding="utf-8"))
    assert result["questions"][0] == old
    assert [q["id"] for q in checked] == ["exam_Q2"]
