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


def test_long_questions_use_long_output_token_budget(context):
    _, book, settings = context
    settings = replace(settings, long_per_request=2)
    items = [_item("Q1", kind="long", group=7, path=book.path),
             _item("Q2", kind="long", group=7, path=book.path)]
    request = solve.make_requests(items, settings, "calc_only")[0]
    assert request.body["max_output_tokens"] == 2 * 2000


def test_bad_request_is_not_retried_or_split(monkeypatch, context):
    from openai import BadRequestError

    _, book, settings = context
    req = solve.make_requests([_item("Q1", path=book.path), _item("Q2", path=book.path)],
                              settings, "calc_only")[0]
    exc = BadRequestError.__new__(BadRequestError)
    Exception.__init__(exc, "bad sk-secret")
    calls = []

    def create(**_):
        calls.append(1)
        raise exc

    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret")
    events = []
    monkeypatch.setattr(solve, "log_event", lambda *args, **kwargs: events.append(kwargs))
    with pytest.raises(RuntimeError, match=r"Lỗi OpenAI không thể thử lại: BadRequestError: bad \[đã ẩn\]"):
        solve.solve_sync(SimpleNamespace(responses=SimpleNamespace(create=create)), [req], settings,
                         "calc_only", [book], file_key="exam")
    assert calls == [1]
    assert events[0]["message"] == "bad [đã ẩn]"


def test_single_incomplete_response_retries_once_with_double_tokens(context):
    _, book, settings = context
    item = _item("Q1", path=book.path)
    req = solve.make_requests([item], settings, "calc_only")[0]
    token_limits = []

    def create(**body):
        token_limits.append(body["max_output_tokens"])
        return SimpleNamespace(status="incomplete", output_text="")

    result = solve.solve_sync(SimpleNamespace(responses=SimpleNamespace(create=create)), [req], settings,
                              "calc_only", [book])
    assert token_limits == [settings.out_tokens_per_q, settings.out_tokens_per_q * 2]
    assert result["Q1"]["status"] == "error"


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
    assert calls[0][1]["rewrite_query"] is False and calls[0][1]["max_num_results"] == 10


def test_search_cleans_query_filters_garbage_and_oversamples(context):
    _, book, _ = context
    calls = []
    chunks = [
        "CÂU HỎI TỰ LƯỢNG GIÁ\nA. một\nB. hai\nC. ba",
        "TÀI LIỆU THAM KHẢO",
        "Nguyen et al. (2020)\nNhà xuất bản Y khoa",
        "| WHO | Tổ chức Y tế Thế giới |\n| ABC | Ví dụ |\n| XYZ | Mẫu |",
        "Chọn một câu đúng",
        "Đoạn sách phù hợp.",
    ]

    def search(store_id, **kwargs):
        calls.append((store_id, kwargs))
        return SimpleNamespace(data=[
            SimpleNamespace(score=0.9, content=[SimpleNamespace(text=chunk)])
            for chunk in chunks
        ])

    client = SimpleNamespace(vector_stores=SimpleNamespace(search=search))
    question = _item("Q1").question
    question.options = ["A. Tâm thất trái", "B. Tâm thất phải",
                        "C. đáp án trống", "D. Đáp án trùng với phương án A"]
    passages = retrieval.search_question(client, question, [book], 1, force=True)
    assert calls[0][1]["query"] == "Tim bơm máu ở đâu? Tâm thất trái Tâm thất phải"
    assert calls[0][1]["max_num_results"] == 2
    assert [passage.text for passage in passages] == ["Đoạn sách phù hợp."]


def test_quote_normalization_matches_math_markdown_and_keeps_model_quote(context):
    _, book, _ = context
    book.path.write_text("# Chỉ số\nBMI 18 $\\text{kg/m}^2$\n", encoding="utf-8")
    quote = "BMI 18 kg/m2"
    passage = retrieval.Passage("BMI 18 $\\text{kg/m}^2$", str(book.path), 0.9)
    result, heading = retrieval.verify_quote(quote, ["S1"], {"S1": passage}, {"S1"}, True)
    assert result == quote
    assert heading == "sách.md > Chỉ số"
    assert retrieval.heading_for_quote(book.path, quote) == heading


def test_result_cache_identity_includes_retrieval_version(monkeypatch, context):
    _, book, settings = context
    item = _item("Q1", path=book.path)
    original = solve.result_cache_path(item, [book], settings, "calc_only")
    monkeypatch.setattr(retrieval, "RETRIEVAL_VERSION", "test-version")
    assert solve.result_cache_path(item, [book], settings, "calc_only") != original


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


def test_validation_warning_exports_and_marks_question_for_review(context, capsys):
    root, book, settings = context
    item = _item("Q1", path=book.path)
    item.question.options = ["A. Tâm thất trái"]
    req = solve.make_requests([item], settings, "calc_only")[0]
    row = {"group_id": 4, "answer": None, "status": "error", "explanation": "Thiếu phương án."}
    out = root / "output"
    path = export._export_exam(root / "exam.pdf", out, "tim-mach", "Tim mạch", [item.question], {"Q1": row})
    assert path.exists()
    assert "không đủ 4 phương án" in capsys.readouterr().out
    manifest = json.loads((out / "exams-manifest.json").read_text(encoding="utf-8"))
    assert manifest["subjects"][0]["exams"][0]["needs_review"] == ["exam_Q1"]


def test_structural_group_error_blocks_export(context):
    root, _, _ = context
    item = _item("Q1")
    out = root / "output"
    with pytest.raises(ValueError, match="group_id ngoài 1..8"):
        export._export_exam(root / "exam.pdf", out, "tim-mach", "Tim mạch",
                            [item.question], {"Q1": {"group_id": 9, "answer": None, "status": "error"}})
    assert not out.exists()


def test_missing_required_result_field_blocks_export(context):
    root, _, _ = context
    item = _item("Q1")
    with pytest.raises(ValueError, match="thiếu trường bắt buộc"):
        export._export_exam(root / "exam.pdf", root / "output", "tim-mach", "Tim mạch",
                            [item.question], {"Q1": {"group_id": 4, "status": "error"}})
    assert not (root / "output").exists()


def test_nested_validation_warning_marks_question_for_review(monkeypatch, context):
    root, book, settings = context
    item = _item("Q1", path=book.path)
    req = solve.make_requests([item], settings, "calc_only")[0]
    results = solve.parse_response(req, _response(req), "calc_only")
    monkeypatch.setattr(export, "validate_exam_data", lambda *a, **k: ["$.questions[0].stem: còn cảnh báo"])
    export._export_exam(root / "exam.pdf", root / "output", "tim-mach", "Tim mạch",
                        [item.question], results)
    manifest = json.loads((root / "output" / "exams-manifest.json").read_text(encoding="utf-8"))
    assert "exam_Q1" in manifest["subjects"][0]["exams"][0]["needs_review"]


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
    pipeline._run_file(exam, exam, root / "output", args, settings, client, [book.path])
    assert calls == ["Q2"]
    assert set(captured["results"]) == {"Q2"}
    assert list(captured["preserved"]) == ["exam_Q1"]


def test_missing_openai_key_fails_before_book_or_ocr(monkeypatch, context):
    root, _, settings = context
    pdf = root / "exam.pdf"
    pdf.write_bytes(b"pdf")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    loaded = [root / ".env"]
    monkeypatch.setattr(pipeline.common, "load_project_env", lambda: loaded)
    monkeypatch.setattr(pipeline, "select_books", lambda *a, **k: pytest.fail("không chọn sách"))
    monkeypatch.setattr(pipeline, "ensure_ocr", lambda *a, **k: pytest.fail("không OCR"))
    events = []
    monkeypatch.setattr(pipeline, "log_event", lambda *a, **k: events.append((a, k)))
    args = SimpleNamespace(book=None, yes=True, subject=None, no_ai_review=False, force=False,
                           retry_failed=False, dry_run=False, mode="sync", formula_mode="calc_only")
    with pytest.raises(ValueError) as exc:
        pipeline._run_file(pdf, pdf, root / "output", args, settings, None, [])
    assert str(exc.value) == f"Chưa có OPENAI_API_KEY trong .env (đã nạp: {loaded[0]})"
    assert events[-1][1]["message"] == str(exc.value)
    assert events[-1][1]["error_class"] == "ValueError"
    log_path = root / "logs" / f"{pipeline.common.make_file_key(pdf)}.log"
    assert "Traceback (most recent call last)" in log_path.read_text(encoding="utf-8")


def test_pipeline_orders_books_before_ocr_and_preprocess(monkeypatch, context):
    root, book, settings = context
    pdf = root / "exam.pdf"
    pdf.write_bytes(b"pdf")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    calls = []
    store = books.BookStore(book.path, book.sha256, "vs-test", "file-test", 500, 100)
    monkeypatch.setattr(pipeline, "save_pending_selection", lambda *a: calls.append("pending"))
    monkeypatch.setattr(pipeline, "ensure_store", lambda *a: calls.append("ensure_store") or store)
    monkeypatch.setattr(pipeline, "save_selection", lambda *a: calls.append("save_selection"))
    monkeypatch.setattr(pipeline, "ensure_ocr", lambda *a: calls.append("ensure_ocr"))
    monkeypatch.setattr(pipeline, "_subject", lambda *a: ("tim-mach", "Tim mạch"))
    def preprocess(*a, **k):
        calls.append("preprocess_pdf")
        return []
    monkeypatch.setattr(pipeline, "preprocess_pdf", preprocess)
    monkeypatch.setattr(pipeline, "log_event", lambda *a, **k: None)
    class Logger:
        def __init__(self, *_): pass
        def finish(self, *_): pass
        def write(self, *_): pass
    monkeypatch.setattr(pipeline, "ExamFileLogger", Logger)
    args = SimpleNamespace(book=[str(book.path)], yes=True, subject="Tim mạch", no_ai_review=True,
                           force=False, retry_failed=False, dry_run=False, mode="sync", formula_mode="calc_only")
    with pytest.raises(ValueError, match="Không tìm thấy câu hỏi"):
        pipeline._run_file(pdf, pdf, root / "output", args, settings, object(), [book.path])
    assert calls == ["pending", "ensure_store", "save_selection",
                     "ensure_ocr", "preprocess_pdf"]


def test_openai_client_error_is_clear_and_stops_before_ocr(monkeypatch, context):
    from openai import OpenAIError
    root, book, settings = context
    pdf = root / "exam.pdf"
    pdf.write_bytes(b"pdf")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setattr(pipeline, "select_books", lambda *a, **k: [book.path])
    monkeypatch.setattr(pipeline, "save_pending_selection", lambda *a: None)
    monkeypatch.setattr(pipeline, "OpenAI", lambda **kwargs: (_ for _ in ()).throw(OpenAIError("bad client")))
    monkeypatch.setattr(pipeline, "ensure_ocr", lambda *a: pytest.fail("không OCR"))
    monkeypatch.setattr(pipeline, "log_event", lambda *a, **k: None)
    class Logger:
        def __init__(self, *_): pass
        def finish(self, *_): pass
        def write(self, *_): pass
    monkeypatch.setattr(pipeline, "ExamFileLogger", Logger)
    args = SimpleNamespace(book=None, yes=True, subject=None, no_ai_review=False, force=False,
                           retry_failed=False, dry_run=False, mode="sync", formula_mode="calc_only")
    with pytest.raises(RuntimeError, match="Không thể khởi tạo OpenAI client"):
        pipeline._run_file(pdf, pdf, root / "out", args, settings, None, [book.path])


def test_run_prints_redacted_error(monkeypatch, context, capsys):
    root, _, settings = context
    pdf = root / "exam.pdf"
    pdf.write_bytes(b"pdf")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-private")
    monkeypatch.setattr(pipeline.common, "resolve_inputs", lambda *a: ([pdf], None))
    monkeypatch.setattr(pipeline.common, "resolve_dir", lambda *a: (root / "out", None))
    monkeypatch.setattr(pipeline, "_scan_inputs", lambda _: [(pdf, root)])
    monkeypatch.setattr(pipeline, "select_books", lambda *a, **k: [])
    monkeypatch.setattr(pipeline, "_run_file", lambda *a: (_ for _ in ()).throw(ValueError("failed sk-private")))
    args = SimpleNamespace(inputs=[str(pdf)], out=str(root / "out"), book=None, yes=True)
    assert pipeline.run(args, settings) == 1
    assert capsys.readouterr().out.strip() == "ValueError: failed [đã ẩn]"


def test_run_selects_books_once_per_source(monkeypatch, context):
    root, book, settings = context
    source = root / "exams"
    source.mkdir()
    pdfs = [source / "first.pdf", source / "second.pdf"]
    for pdf in pdfs:
        pdf.write_bytes(b"pdf")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setattr(pipeline.common, "resolve_inputs", lambda *a: ([source], None))
    monkeypatch.setattr(pipeline.common, "resolve_dir", lambda *a: (root / "out", None))
    monkeypatch.setattr(pipeline, "_scan_inputs", lambda _: [(pdf, source) for pdf in pdfs])
    selections = []
    monkeypatch.setattr(pipeline, "select_books",
                        lambda *a, **k: selections.append(a[0]) or [book.path])
    runs = []
    monkeypatch.setattr(pipeline, "_run_file",
                        lambda *args: runs.append((args[0], args[-1])))
    args = SimpleNamespace(inputs=[str(source)], out=str(root / "out"), book=[str(book.path)],
                           yes=True)

    assert pipeline.run(args, settings) == 0
    assert selections == [source.resolve()]
    assert runs == [(pdf, [book.path]) for pdf in pdfs]


def test_pending_book_selection_does_not_rewrite_unchanged_config(context):
    root, book, _ = context
    source = root / "exams"
    source.mkdir()
    config_path = source / ".vectorstore.json"
    payload = {"book_path": str(book.path.resolve()),
               "book_sha256": books.common.file_sha256(book.path),
               "vector_store_id": "vs-existing", "file_id": "file-existing",
               "chunk": 500, "overlap": 100}
    config_path.write_text(json.dumps(payload), encoding="utf-8")
    before = config_path.read_text(encoding="utf-8")

    books.save_pending_selection(source, [book.path])
    books.save_selection(source, [books.BookStore(
        book.path, payload["book_sha256"], "vs-existing", "file-existing", 500, 100,
    )])

    assert config_path.read_text(encoding="utf-8") == before


def test_retry_failed_preserves_image_error_without_retry(context):
    root, _, _ = context
    path = root / "previous.json"
    path.write_text(json.dumps({"questions": [{"id": "exam_Q1", "status": "error"}]}), encoding="utf-8")
    image = QuestionItem(id="Q1", q_num="1", stem="Câu hỏi hình", has_image=True)
    failures, preserved = pipeline._previous(path, [image], "exam")
    assert failures == set()
    assert preserved == {"exam_Q1": {"id": "exam_Q1", "status": "error"}}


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
    path = export._export_exam(root / "exam.pdf", root / "not-blocked", "noi-tiet", "Noi Tiet", [item.question], result)
    assert path.exists()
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
