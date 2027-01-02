import json
import re
import unicodedata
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
    assert request.body["max_output_tokens"] == 2 * 2000 + settings.reasoning_reserve_long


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
    results = solve.solve_sync(SimpleNamespace(responses=SimpleNamespace(create=create)), [req], settings,
                               "calc_only", [book], file_key="exam")
    assert calls == [1]
    assert {qid for qid, row in results.items() if row["status"] == "error"} == {"Q1", "Q2"}
    assert all("Lỗi OpenAI không thể thử lại: BadRequestError: bad [đã ẩn]" in row["explanation"]
               for row in results.values())
    assert events[0]["message"] == "bad [đã ẩn]"


def test_incomplete_response_is_not_retried(context):
    _, book, settings = context
    item = _item("Q1", path=book.path)
    req = solve.make_requests([item], settings, "calc_only")[0]
    token_limits = []

    def create(**body):
        token_limits.append(body["max_output_tokens"])
        return SimpleNamespace(status="incomplete", output_text="")

    result = solve.solve_sync(SimpleNamespace(responses=SimpleNamespace(create=create)), [req], settings,
                              "calc_only", [book])
    assert token_limits == [settings.out_tokens_per_q + settings.reasoning_reserve_short]
    assert result["Q1"]["status"] == "error"
    assert result["Q1"]["answer"] is None

def test_response_ids_and_quote_grounding(context):
    _, book, settings = context
    req = solve.make_requests([_item("Q1", raw_key="A", path=book.path), _item("Q2", raw_key="B", path=book.path)], settings, "calc_only")[0]
    outcome = solve.parse_response(req, _response(req), "calc_only")
    assert outcome.results["Q1"]["status"] == "verified"
    assert outcome.results["Q2"]["status"] == "conflict"
    assert outcome.results["Q1"]["note_ref"] == "sách.md > Chương Một"
    wrong_quote = solve.parse_response(req, _response(req, quote="Đoạn bịa ra"), "calc_only")
    assert wrong_quote.results["Q1"]["textbook_excerpt"] is None
    assert any(solve.FIELD_QUOTE_UNVERIFIED in text for text in wrong_quote.warnings["Q1"])
    response = _response(req)
    data = json.loads(response.output_text)
    data["results"][1]["id"] = "Q1"
    response.output_text = json.dumps(data)
    duplicate = solve.parse_response(req, response, "calc_only")
    assert duplicate.question_errors["Q1"]["code"] == solve.QUESTION_DUPLICATE
    assert duplicate.question_errors["Q2"]["code"] == solve.QUESTION_MISSING
    data["results"] = data["results"][:1]
    response.output_text = json.dumps(data)
    missing = solve.parse_response(req, response, "calc_only")
    assert set(missing.results) == {"Q1"}
    assert missing.question_errors["Q2"]["code"] == solve.QUESTION_MISSING


def test_malformed_response_is_reported_without_split(context):
    _, book, settings = context
    req = solve.make_requests([_item("Q1", path=book.path), _item("Q2", path=book.path)], settings, "calc_only")[0]
    calls = []

    class Responses:
        def create(self, **body):
            payload = json.loads(body["input"][1]["content"][0]["text"])
            calls.append([q["id"] for q in payload["questions"]])
            return SimpleNamespace(status="completed", output_text="{")

    results = solve.solve_sync(SimpleNamespace(responses=Responses()), [req], settings, "calc_only", [book])
    assert calls == [["Q1", "Q2"]]
    assert set(results) == {"Q1", "Q2"}
    assert all(row["status"] == "error" for row in results.values())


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


def test_search_retries_transient_error_and_counts_diagnostic(monkeypatch, context):
    root, book, _ = context
    monkeypatch.setattr(retrieval.common, "ROOT_DIR", root)
    monkeypatch.setattr(solve, "_retry_delay", lambda _: 0)
    monkeypatch.setattr(solve.time, "sleep", lambda _: None)
    diagnostics, calls = [], []

    class ServiceUnavailable(Exception):
        status_code = 503

    def search(*args, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            raise ServiceUnavailable("temporarily unavailable")
        return SimpleNamespace(data=[SimpleNamespace(
            score=0.9, content=[SimpleNamespace(text="Tim bơm máu")])])

    monkeypatch.setattr(retrieval, "log_diagnostic",
                        lambda *args, **kwargs: diagnostics.append((args, kwargs)))
    metrics = {}
    question = _item("Q1").question
    result = retrieval.search_question(
        SimpleNamespace(vector_stores=SimpleNamespace(search=search)), question,
        [book], 5, force=True, metrics=metrics, file_key="exam", max_retries=2)

    assert [passage.text for passage in result] == ["Tim bơm máu"]
    assert len(calls) == 2
    assert metrics["retries"] == 1
    assert diagnostics[0][1]["event"] == "retry"
    assert diagnostics[0][1]["question_id"] == "Q1"
    assert diagnostics[0][1]["attempt"] == 1


def test_search_does_not_retry_bad_request(monkeypatch, context):
    from openai import BadRequestError

    _, book, _ = context
    error = BadRequestError.__new__(BadRequestError)
    Exception.__init__(error, "invalid request")
    calls = []

    def search(*args, **kwargs):
        calls.append(1)
        raise error

    with pytest.raises(RuntimeError, match="BadRequestError"):
        retrieval.search_question(
            SimpleNamespace(vector_stores=SimpleNamespace(search=search)),
            _item("Q1").question, [book], 5, force=True, max_retries=3)
    assert calls == [1]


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
    passages = retrieval.search_question(client, question, [book], 5, force=True)
    texts = [passage.text for passage in passages]
    assert calls[0][1]["query"] == "Tim bơm máu ở đâu? Tâm thất trái Tâm thất phải"
    assert calls[0][1]["max_num_results"] == 10
    assert not any("TỰ LƯỢNG GIÁ" in text for text in texts)
    assert "TÀI LIỆU THAM KHẢO" not in texts
    assert "Chọn một câu đúng" not in texts
    assert "Nguyen et al. (2020)\nNhà xuất bản Y khoa" in texts
    assert any("| WHO |" in text for text in texts)
    assert "Đoạn sách phù hợp." in texts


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


@pytest.mark.parametrize("field", [
    "file_search_results_short",
    "short_search_group",
    "long_search_group",
])
def test_result_cache_key_changes_for_each_retrieval_setting(context, field):
    _, book, settings = context
    item = _item("Q1", path=book.path)
    original = solve.result_cache_path(item, [book], settings, "calc_only")
    changed = replace(settings, **{field: getattr(settings, field) + 1})
    assert solve.result_cache_path(item, [book], changed, "calc_only") != original


def test_result_cache_key_tracks_search_result_cap(monkeypatch, context):
    _, book, settings = context
    item = _item("Q1", path=book.path)
    original = solve.result_cache_path(item, [book], settings, "calc_only")
    monkeypatch.setattr(retrieval, "MAX_SEARCH_RESULTS", retrieval.MAX_SEARCH_RESULTS + 1)
    assert solve.result_cache_path(item, [book], settings, "calc_only") != original


def test_result_cache_key_tracks_query_length_cap(monkeypatch, context):
    _, book, settings = context
    item = _item("Q1", path=book.path)
    original = solve.result_cache_path(item, [book], settings, "calc_only")
    monkeypatch.setattr(retrieval, "MAX_QUERY_CHARS", retrieval.MAX_QUERY_CHARS + 1)
    assert solve.result_cache_path(item, [book], settings, "calc_only") != original


def test_result_cache_key_ignores_non_retrieval_settings(context):
    _, book, settings = context
    item = _item("Q1", path=book.path)
    original = solve.result_cache_path(item, [book], settings, "calc_only")
    assert solve.result_cache_path(item, [book], settings, "calc_only") == original
    unrelated = replace(settings, review_model=settings.review_model + "-other")
    assert solve.result_cache_path(item, [book], unrelated, "calc_only") == original


def test_export_golden_keys_status_manifest_and_backup(context):
    root, book, settings = context
    q1, q2 = _item("Q1", raw_key="A", path=book.path), _item("Q2", raw_key="B", path=book.path)
    req = solve.make_requests([q1, q2], settings, "calc_only")[0]
    results = solve.parse_response(req, _response(req), "calc_only").results
    out = root / "output"
    path = export._export_exam(root / "Y22-90.pdf", out, "tim-mach", "Tim mạch", [q1.question, q2.question], results)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert list(data) == ["exam_id", "cohort", "subject", "subject_label", "title", "default_time_sec", "question_count", "questions"]
    assert list(data["questions"][0]) == ["id", "exam_id", "cohort", "num", "group_id", "group_name", "stem", "options", "answer", "status", "legacy_key", "student_note", "hint", "formula_work", "explanation", "textbook_excerpt", "note_ref", "image", "_huong_dan", "image_path"]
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
    results = solve.parse_response(req, _response(req), "calc_only").results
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
    monkeypatch.setattr(pipeline, "ensure_stores", lambda *args: [book])
    monkeypatch.setattr(pipeline, "save_selection", lambda *args: None)
    monkeypatch.setattr(pipeline, "log_event", lambda *args, **kwargs: None)
    monkeypatch.setattr(pipeline, "search_grouped_questions",
                        lambda *args, **kwargs: {q2.question.id: q2.passages})
    monkeypatch.setattr(pipeline, "ExamFileLogger", lambda *args: SimpleNamespace(write=lambda *a, **k: None, finish=lambda *a: None))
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


def test_pipeline_preprocesses_before_ensuring_stores(monkeypatch, context):
    root, book, settings = context
    pdf = root / "exam.pdf"
    pdf.write_bytes(b"pdf")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    calls = []
    store = books.BookStore(book.path, book.sha256, "vs-test", "file-test", 500, 100)
    monkeypatch.setattr(pipeline, "save_pending_selection", lambda *a: calls.append("pending"))
    monkeypatch.setattr(pipeline, "ensure_stores", lambda *a: calls.append("ensure_stores") or [store])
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
        def write(self, *_args, **_kwargs): pass
    monkeypatch.setattr(pipeline, "ExamFileLogger", Logger)
    args = SimpleNamespace(book=[str(book.path)], yes=True, subject="Tim mạch", no_ai_review=True,
                           force=False, retry_failed=False, dry_run=False, mode="sync", formula_mode="calc_only")
    with pytest.raises(ValueError, match="Không tìm thấy câu hỏi"):
        pipeline._run_file(pdf, pdf, root / "output", args, settings, object(), [book.path])
    assert calls == ["pending", "ensure_ocr", "preprocess_pdf"]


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
        def write(self, *_args, **_kwargs): pass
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


def test_run_returns_waiting_status_when_batch_is_still_running(monkeypatch, context):
    root, _, settings = context
    pdf = root / "exam.pdf"
    pdf.write_bytes(b"pdf")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setattr(pipeline.common, "resolve_inputs", lambda *a: ([pdf], None))
    monkeypatch.setattr(pipeline.common, "resolve_dir", lambda *a: (root / "out", None))
    monkeypatch.setattr(pipeline, "_scan_inputs", lambda _: [(pdf, root)])
    monkeypatch.setattr(pipeline, "select_books", lambda *a, **k: [])
    monkeypatch.setattr(pipeline, "_run_file", lambda *a: True)
    args = SimpleNamespace(inputs=[str(pdf)], out=str(root / "out"), book=None, yes=True)

    assert pipeline.run(args, settings) == 3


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
               "chunk": 500, "overlap": 100,
               "store": {"vector_store_id": "vs-existing",
                         "fingerprint": books._store_fingerprint([
                             {"book_sha256": books.common.file_sha256(book.path),
                              "chunk": 500, "overlap": 100}]),
                         "chunk": 500, "overlap": 100,
                         "expires_after": dict(books._EXPIRES_AFTER),
                         "files": {books.common.file_sha256(book.path): "file-existing"}}}
    config_path.write_text(json.dumps(payload), encoding="utf-8")
    before = config_path.read_text(encoding="utf-8")

    books.save_pending_selection(source, [book.path])
    books.save_selection(source, [books.BookStore(
        book.path, payload["book_sha256"], "vs-existing", "file-existing", 500, 100,
    )])

    assert config_path.read_text(encoding="utf-8") == before


def test_retry_failed_replaces_old_image_answers_with_manual_review_result(context):
    root, _, _ = context
    path = root / "previous.json"
    path.write_text(json.dumps({"questions": [{"id": "exam_Q1", "status": "verified", "answer": "A"}]}),
                    encoding="utf-8")
    image = QuestionItem(id="Q1", q_num="1", stem="Câu hỏi hình", has_image=True)
    failures, preserved = pipeline._previous(path, [image], "exam")
    assert failures == {"Q1"}
    assert preserved == {}


def test_pipeline_never_searches_or_solves_image_questions(monkeypatch, context, capsys):
    root, book, settings = context
    pdf = root / "exam.pdf"
    pdf.write_bytes(b"pdf")
    image = QuestionItem(id="Q7_7", q_num="7", stem="Quan sát tiêu bản", has_image=True,
                         image_path=".cache/exam_gpt/images/exam__hash/exam__hash_Q7_7_p2.png",
                         page_idx=1)
    failed_image = QuestionItem(id="Q8_8", q_num="8", stem="Đọc sơ đồ", image_error=True,
                                page_idx=2)
    regular = _item("Q8", path=book.path)
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    monkeypatch.setattr(pipeline, "save_pending_selection", lambda *_: None)
    monkeypatch.setattr(pipeline, "ensure_ocr", lambda path: path)
    monkeypatch.setattr(pipeline, "_subject", lambda *_: ("tim-mach", "Tim mạch"))
    monkeypatch.setattr(pipeline, "preprocess_pdf",
                        lambda *_args, **_kwargs: [image, failed_image, regular.question])
    monkeypatch.setattr(pipeline, "ensure_stores", lambda *_: [book])
    monkeypatch.setattr(pipeline, "save_selection", lambda *_: None)
    monkeypatch.setattr(pipeline, "_warn_duplicates", lambda *_: None)
    monkeypatch.setattr(pipeline, "log_event", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(pipeline, "log_diagnostic", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(pipeline, "log_prompt", lambda text: captured.setdefault("summary", text))
    monkeypatch.setattr(pipeline, "load_result", lambda *_: None)
    searched = []
    monkeypatch.setattr(
        pipeline, "search_grouped_questions",
        lambda _client, questions, *_args, **_kwargs:
            searched.extend(q.id for q, _, _ in questions) or {regular.question.id: []})
    solved = []
    monkeypatch.setattr(
        pipeline, "solve_sync",
        lambda _client, requests, *_args, **_kwargs:
            solved.extend(item.question.id for req in requests for item in req.questions)
            or {regular.question.id: {"group_id": 4, "answer": "A", "status": "ai_only",
                                      "textbook_excerpt": "quote"}})
    captured = {}
    class Logger:
        def __init__(self, *_): pass
        def write(self, *_args, **_kwargs): pass
        def finish(self, *_args): pass

    monkeypatch.setattr(pipeline, "ExamFileLogger", Logger)
    monkeypatch.setattr(pipeline, "_export_exam",
                        lambda _pdf, _out, _subject, _label, _questions, results, **_kwargs:
                            captured.update(results=results) or root / "exam.json")
    args = SimpleNamespace(subject="Tim mạch", no_ai_review=True, dry_run=False, yes=True,
                           force=False, retry_failed=False, mode="sync", formula_mode="calc_only",
                           book=[str(book.path)])

    pipeline._run_file(pdf, pdf, root / "output", args, settings, object(), [book.path])

    assert searched == ["Q8"] and solved == ["Q8"]
    image_result = captured["results"]["Q7_7"]
    assert image_result["answer"] is None and image_result["explanation"] is None
    assert image_result["image_path"] == image.image_path
    assert image.image_path in image_result["_huong_dan"]
    failed_result = captured["results"]["Q8_8"]
    assert failed_result["answer"] is None and failed_result["image_path"] is None
    assert "Không tạo được ảnh" in failed_result["_huong_dan"]
    output = capsys.readouterr().out
    assert "Câu có hình ảnh — KHÔNG giải tự động" in output
    assert "exam__hash_Q7_7_p2.png" in output
    assert "KHÔNG TẠO ĐƯỢC ẢNH" in output
    assert "Tổng: 3 câu | 1 giải tự động | 2 câu hình" in captured["summary"]


def test_summary_reports_all_questions_as_automatically_solved_without_images():
    summary = pipeline._format_summary([QuestionItem(id=f"Q{i}", q_num=str(i), stem="Câu hỏi")
                                        for i in range(50)], {}, {"image_unprocessed": 0})
    assert "Tổng: 50 câu | 50 giải tự động | 0 câu hình" in summary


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
    result = solve.parse_response(req, _response(req), "calc_only").results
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
    results = solve.parse_response(req, _response(req), "calc_only").results
    checked = []
    monkeypatch.setattr(export, "validate_exam_data", lambda data, **kwargs: checked.extend(data["questions"]) or [])
    path = export._export_exam(root / "exam.pdf", root / "out", "tim-mach", "Tim mạch",
                               [first.question, second.question], results, preserved={"exam_Q1": old})
    result = json.loads(path.read_text(encoding="utf-8"))
    assert result["questions"][0] == old
    assert [q["id"] for q in checked] == ["exam_Q2"]


def test_question_error_keeps_other_questions(context):
    _, book, settings = context
    settings = replace(settings, short_per_request=15)
    items = [_item(f"Q{number}", path=book.path) for number in range(1, 16)]
    req = solve.make_requests(items, settings, "calc_only")[0]
    response = _response(req)
    data = json.loads(response.output_text)
    data["results"][7]["answer"] = "Z"
    response.output_text = json.dumps(data, ensure_ascii=False)
    outcome = solve.parse_response(req, response, "calc_only")
    assert len(outcome.results) == 14
    assert outcome.question_errors["Q8"]["code"] == solve.QUESTION_ANSWER_LABEL_INVALID


def test_source_from_another_question_is_warning(context):
    _, book, settings = context
    first, second = _item("Q1", path=book.path), _item("Q2", path=book.path)
    second.passages = [retrieval.Passage("Phổi trao đổi khí.", str(book.path), 0.8)]
    req = solve.make_requests([first, second], settings, "calc_only")[0]
    response = _response(req)
    data = json.loads(response.output_text)
    data["results"][0]["source_ids"] = ["S2"]
    response.output_text = json.dumps(data, ensure_ascii=False)
    outcome = solve.parse_response(req, response, "calc_only")
    row = outcome.results["Q1"]
    assert row["answer"] == "A"
    assert row["textbook_excerpt"] is None
    assert row["note_ref"] == "Nguồn không thuộc câu"
    assert any(solve.FIELD_SOURCE_NOT_ALLOWED in text for text in outcome.warnings["Q1"])

def test_answer_label_with_option_text_is_normalized(context):
    _, book, settings = context
    req = solve.make_requests([_item("Q1", path=book.path)], settings, "calc_only")[0]
    outcome = solve.parse_response(req, _response(req, answer="A. Tâm thất trái"), "calc_only")
    assert outcome.results["Q1"]["answer"] == "A"
    assert "Q1" not in outcome.question_errors


def test_grounded_false_appends_uncertain_note_once(context):
    _, book, settings = context
    req = solve.make_requests([_item("Q1", path=book.path)], settings, "calc_only")[0]
    response = _response(req)
    data = json.loads(response.output_text)
    data["results"][0].update(grounded=False, quote=None, source_ids=[],
                              explanation="Giải thích. " + solve.ANSWER_UNCERTAIN_NOTE)
    response.output_text = json.dumps(data, ensure_ascii=False)
    outcome = solve.parse_response(req, response, "calc_only")
    explanation = outcome.results["Q1"]["explanation"]
    assert explanation.endswith(solve.ANSWER_UNCERTAIN_NOTE)
    assert explanation.count(solve.ANSWER_UNCERTAIN_NOTE) == 1
    assert any(solve.ANSWER_UNCERTAIN in text for text in outcome.warnings["Q1"])

    response = _response(req)
    data = json.loads(response.output_text)
    data["results"][0].update(grounded=False, quote=None, source_ids=[])
    response.output_text = json.dumps(data, ensure_ascii=False)
    plain = solve.parse_response(req, response, "calc_only")
    assert plain.results["Q1"]["explanation"].endswith(solve.ANSWER_UNCERTAIN_NOTE)
    assert plain.results["Q1"]["explanation"].count(solve.ANSWER_UNCERTAIN_NOTE) == 1


def test_uncertain_answer_is_warning_not_error(context):
    _, book, settings = context
    req = solve.make_requests([_item("Q1", path=book.path)], settings, "calc_only")[0]
    response = _response(req)
    data = json.loads(response.output_text)
    data["results"][0]["explanation"] = "Giải thích. " + solve.ANSWER_UNCERTAIN_NOTE
    response.output_text = json.dumps(data, ensure_ascii=False)
    outcome = solve.parse_response(req, response, "calc_only")
    assert outcome.results["Q1"]["status"] == "ai_only"
    assert outcome.results["Q1"]["explanation"].endswith(solve.ANSWER_UNCERTAIN_NOTE)
    assert any(solve.ANSWER_UNCERTAIN in text for text in outcome.warnings["Q1"])


def test_duplicate_option_label_is_remapped_to_original(context):
    _, book, settings = context
    item = _item("Q1", path=book.path)
    item.question.options = ["A. Tâm thất trái", "B. đáp án trùng với A",
                             "C. Tĩnh mạch chủ", "D. Mao mạch phổi"]
    req = solve.make_requests([item], settings, "calc_only")[0]
    outcome = solve.parse_response(req, _response(req, answer="B"), "calc_only")
    assert outcome.results["Q1"]["answer"] == "A"
    assert any(solve.ANSWER_LABEL_REMAPPED in text for text in outcome.warnings["Q1"])
    assert solve.ANSWER_UNCERTAIN_NOTE not in outcome.results["Q1"]["explanation"]


def test_empty_answer_option_is_still_invalid(context):
    _, book, settings = context
    item = _item("Q1", path=book.path)
    item.question.options = ["A. Tâm thất trái", "B. đáp án trống",
                             "C. Tĩnh mạch chủ", "D. Mao mạch phổi"]
    req = solve.make_requests([item], settings, "calc_only")[0]
    outcome = solve.parse_response(req, _response(req, answer="B"), "calc_only")
    assert outcome.question_errors["Q1"]["code"] == solve.QUESTION_ANSWER_LABEL_INVALID


def test_error_result_uses_raw_key_and_keeps_error_status(context):
    _, book, _ = context
    item = _item("Q1", raw_key="A", path=book.path)
    row = solve.error_result(item, "Lỗi OpenAI không thể thử lại.")
    assert row["answer"] == "A"
    assert row["status"] == "error"
    assert row["explanation"].startswith("Lỗi OpenAI không thể thử lại.")
    assert "Đáp án lấy từ khóa cũ trong PDF, AI chưa giải được." in row["explanation"]
    assert solve.ANSWER_UNCERTAIN_NOTE in row["explanation"]


def test_error_result_without_valid_raw_key_has_no_answer(context):
    _, book, _ = context
    item = _item("Q1", path=book.path)
    assert solve.error_result(item, "lỗi")["answer"] is None
    item.question.raw_key = "đáp án trùng"
    assert solve.error_result(item, "lỗi")["answer"] is None


@pytest.mark.parametrize("raw_key", ["A.", "a)"])
def test_error_result_normalizes_raw_key_with_punctuation(context, raw_key):
    _, book, _ = context
    item = _item("Q1", raw_key=raw_key, path=book.path)
    row = solve.error_result(item, "lỗi")
    assert row["answer"] == "A"
    assert row["status"] == "error"


def test_error_result_remaps_raw_key_pointing_to_duplicate_option(context):
    _, book, _ = context
    item = _item("Q1", raw_key="C", path=book.path)
    item.question.options = ["A. Tâm thất trái", "B. Tâm thất phải",
                             "C. Đáp án trùng với A", "D. Mao mạch phổi"]
    row = solve.error_result(item, "lỗi")
    assert row["answer"] == "A"
    assert row["status"] == "error"


def test_error_result_raw_key_on_empty_option_has_no_answer(context):
    _, book, _ = context
    item = _item("Q1", raw_key="B", path=book.path)
    item.question.options = ["A. Tâm thất trái", "B. Đáp án trống",
                             "C. Tĩnh mạch chủ", "D. Mao mạch phổi"]
    assert solve.error_result(item, "lỗi")["answer"] is None


def test_duplicate_option_nfd_text_is_remapped(context):
    _, book, settings = context
    item = _item("Q1", path=book.path)
    item.question.options[3] = unicodedata.normalize("NFD", "D. đáp án trùng với B")
    req = solve.make_requests([item], settings, "calc_only")[0]
    outcome = solve.parse_response(req, _response(req, answer="D"), "calc_only")
    assert outcome.results["Q1"]["answer"] == "B"
    assert any(solve.ANSWER_LABEL_REMAPPED in text for text in outcome.warnings["Q1"])


@pytest.mark.parametrize("variant", ["trùng đáp án A", "Trùng với A",
                                     "đáp án trùng A", "trùng với phương án A"])
def test_duplicate_option_variants_are_remapped(context, variant):
    _, book, settings = context
    item = _item("Q1", path=book.path)
    item.question.options[3] = f"D. {variant}"
    req = solve.make_requests([item], settings, "calc_only")[0]
    outcome = solve.parse_response(req, _response(req, answer="D"), "calc_only")
    assert outcome.results["Q1"]["answer"] == "A"
    assert any(solve.ANSWER_LABEL_REMAPPED in text for text in outcome.warnings["Q1"])


def test_duplicate_variant_label_excluded_from_labels(context):
    _, book, _ = context
    item = _item("Q1", path=book.path)
    item.question.options[1] = "B. trùng đáp án A"
    assert solve._labels(item.question) == {"A", "C", "D"}


@pytest.mark.parametrize("text", ["Trùng với A. baumannii", "Trùng với D-dimer",
                                  "trùng với B. pertussis",
                                  "Đáp án trống ở cột C của bảng"])
def test_real_content_starting_with_trung_is_not_placeholder(context, text):
    _, book, _ = context
    item = _item("Q1", path=book.path)
    item.question.options[3] = f"D. {text}"
    assert solve._placeholder_kind(item.question.options[3]) is None
    assert "D" in solve._labels(item.question)


@pytest.mark.parametrize("variant", ["Đáp án trùng với A.", "trùng với A)",
                                     "Đáp án trùng với A (lỗi đề)"])
def test_duplicate_placeholder_with_trailing_note_is_remapped(context, variant):
    _, book, settings = context
    item = _item("Q1", path=book.path)
    item.question.options[3] = f"D. {variant}"
    req = solve.make_requests([item], settings, "calc_only")[0]
    outcome = solve.parse_response(req, _response(req, answer="D"), "calc_only")
    assert outcome.results["Q1"]["answer"] == "A"
    assert any(solve.ANSWER_LABEL_REMAPPED in text for text in outcome.warnings["Q1"])


def test_manifest_marks_uncertain_note_question_for_review(context):
    root, book, settings = context
    item = _item("Q1", path=book.path)
    req = solve.make_requests([item], settings, "calc_only")[0]
    results = solve.parse_response(req, _response(req), "calc_only").results
    results["Q1"]["explanation"] = "Giải thích. " + solve.ANSWER_UNCERTAIN_NOTE
    out = root / "output"
    export._export_exam(root / "exam.pdf", out, "tim-mach", "Tim mạch", [item.question], results)
    manifest = json.loads((out / "exams-manifest.json").read_text(encoding="utf-8"))
    assert "exam_Q1" in manifest["subjects"][0]["exams"][0]["needs_review"]


def test_solver_prompt_requires_answer_and_uncertain_note():
    from src.core.prompts import PROMPTS_DIR, render_prompt
    text = (PROMPTS_DIR / "exam_gpt_solver.md").read_text(encoding="utf-8")
    assert "answer=null" not in text
    assert solve.ANSWER_UNCERTAIN_NOTE in text
    assert set(re.findall(r"\$([A-Za-z_][A-Za-z0-9_]*)", text)) == {"max_sources", "formula_mode"}
    rendered = render_prompt("exam_gpt_solver", formula_mode="calc_only", max_sources=3)
    assert solve.ANSWER_UNCERTAIN_NOTE in rendered


def test_truncated_incomplete_response_keeps_finished_questions(context):
    _, book, settings = context
    req = solve.make_requests([_item("Q1", path=book.path), _item("Q2", path=book.path)],
                              settings, "calc_only")[0]
    response = _response(req)
    cut = response.output_text.index('{"id": "Q2"')
    response.status = "incomplete"
    response.output_text = response.output_text[:cut]
    outcome = solve.parse_response(req, response, "calc_only")
    assert outcome.request_error is None
    assert outcome.salvaged == 1
    assert set(outcome.results) == {"Q1"}
    assert outcome.question_errors["Q2"]["code"] == solve.QUESTION_MISSING


def test_question_with_single_option_is_input_incomplete(context):
    _, book, settings = context
    item = _item("Q1", path=book.path)
    item.question.options = ["A. Tâm thất trái"]
    req = solve.make_requests([item], settings, "calc_only")[0]
    outcome = solve.parse_response(req, _response(req), "calc_only")
    assert outcome.question_errors["Q1"]["code"] == solve.QUESTION_INPUT_INCOMPLETE

def test_formula_mismatch_is_warning_not_error(context):
    _, book, settings = context
    item = _item("Q1", path=book.path)
    req = solve.make_requests([item], settings, "off")[0]
    response = _response(req)
    data = json.loads(response.output_text)
    data["results"][0]["formula_work"] = ""
    response.output_text = json.dumps(data)
    outcome = solve.parse_response(req, response, "off")
    assert outcome.results["Q1"]["status"] != "error"
    assert "Q1" not in outcome.warnings
    req_all = solve.make_requests([item], settings, "all")[0]
    response = _response(req_all)
    data = json.loads(response.output_text)
    data["results"][0]["formula_work"] = "Không có phép tính."
    response.output_text = json.dumps(data)
    assert "Q1" not in solve.parse_response(req_all, response, "all").warnings
    data["results"][0]["formula_work"] = None
    response.output_text = json.dumps(data)
    warned = solve.parse_response(req_all, response, "all")
    assert any(solve.FIELD_FORMULA_MODE_MISMATCH in text for text in warned.warnings["Q1"])


def test_math_intent_excludes_non_math_and_keeps_calculations():
    from src.llm.exam_gpt.preprocess import MATH_INTENT_RE

    for text in ("Viêm mạn tính thường gặp", "Viêm cấp tính", "Tính chất của enzyme",
                 "Giới tính nam", "Tỷ lệ mắc bệnh cao nhất ở", "Đặc tính dược lý",
                 "Kháng sinh nào là lựa chọn đầu tay?"):
        assert not MATH_INTENT_RE.search(text), text
    for text in ("Tính BMI của bệnh nhân cao 1,7 m nặng 60 kg", "Cần bao nhiêu kcal/ngày?",
                 "Xác suất sinh con bị bệnh là bao nhiêu?", "Tần số alen A",
                 "Bệnh nhân nặng 60 kg, cao 1,7 m", "Tính toán liều thuốc"):
        assert MATH_INTENT_RE.search(text), text


def test_rate_limit_is_retried_with_backoff(monkeypatch, context):
    from openai import RateLimitError

    _, book, settings = context
    req = solve.make_requests([_item("Q1", path=book.path)], settings, "calc_only")[0]
    error = RateLimitError.__new__(RateLimitError)
    Exception.__init__(error, "429 rate limit")
    calls, sleeps = [], []
    monkeypatch.setattr(solve.time, "sleep", lambda seconds: sleeps.append(seconds))

    def create(**body):
        calls.append(1)
        if len(calls) == 1:
            raise error
        return _response(req)

    results = solve.solve_sync(SimpleNamespace(responses=SimpleNamespace(create=create)), [req], settings,
                               "calc_only", [book])
    assert len(calls) == 2
    assert sleeps == [solve._retry_delay(0)]
    assert results["Q1"]["status"] != "error"


def test_nonretryable_error_preserves_prior_results_and_marks_unsent_requests(monkeypatch, context):
    from openai import RateLimitError

    _, book, settings = context
    settings = replace(settings, short_per_request=1)
    requests = solve.make_requests([_item(f"Q{i}", path=book.path) for i in range(1, 4)],
                                   settings, "calc_only")
    error = RateLimitError.__new__(RateLimitError)
    Exception.__init__(error, "Error code: 429 - {'code': 'insufficient_quota'}")
    calls = []
    metrics = {"request_errors": 0}

    def create(**body):
        calls.append(1)
        if len(calls) == 1:
            return _response(requests[0])
        raise error

    results = solve.solve_sync(SimpleNamespace(responses=SimpleNamespace(create=create)), requests, settings,
                               "calc_only", [book], metrics=metrics)
    assert results["Q1"]["status"] == "ai_only"
    assert results["Q2"]["status"] == results["Q3"]["status"] == "error"
    assert "insufficient_quota" in results["Q2"]["explanation"]
    assert "Không gửi request" in results["Q3"]["explanation"]
    assert len(calls) == 2
    assert metrics["request_errors"] == 2
    assert metrics["fatal_api_errors"] == 1
    assert "insufficient_quota" in metrics["fatal_api_error_message"]


def test_pipeline_exports_results_and_returns_failure_for_quota(monkeypatch, context, capsys):
    from openai import BadRequestError

    root, book, settings = context
    settings = replace(settings, short_per_request=1)
    pdf = root / "exam.pdf"
    pdf.write_bytes(b"pdf")
    prepared = [_item(f"Q{i}", path=book.path) for i in range(1, 4)]
    requests = solve.make_requests(prepared, settings, "calc_only")
    quota = BadRequestError.__new__(BadRequestError)
    Exception.__init__(quota, "Error code: 429 - {'code': 'insufficient_quota'}")
    calls, exported, logged = [], {}, []

    def create(**_body):
        index = len(calls)
        calls.append(index)
        if index == 0:
            return _response(requests[0])
        raise quota

    client = SimpleNamespace(responses=SimpleNamespace(create=create))
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setattr(pipeline.common, "resolve_inputs", lambda *args: ([pdf], None))
    monkeypatch.setattr(pipeline.common, "resolve_dir", lambda *args: (root / "out", None))
    monkeypatch.setattr(pipeline, "_scan_inputs", lambda _: [(pdf, root)])
    monkeypatch.setattr(pipeline, "select_books", lambda *args, **kwargs: [book.path])
    monkeypatch.setattr(pipeline, "save_pending_selection", lambda *args: None)
    monkeypatch.setattr(pipeline, "save_selection", lambda *args: None)
    monkeypatch.setattr(pipeline, "ensure_stores", lambda *args: [book])
    monkeypatch.setattr(pipeline, "ensure_ocr", lambda path: path)
    monkeypatch.setattr(pipeline, "_subject", lambda *args: ("tim-mach", "Tim mạch"))
    monkeypatch.setattr(pipeline, "preprocess_pdf", lambda *args, **kwargs: [item.question for item in prepared])
    monkeypatch.setattr(pipeline, "search_grouped_questions",
                        lambda *args, **kwargs: {item.question.id: item.passages for item in prepared})
    monkeypatch.setattr(pipeline, "_new_openai_client", lambda: client)
    monkeypatch.setattr(pipeline, "log_event", lambda *args, **kwargs: logged.append((args, kwargs)))
    monkeypatch.setattr(pipeline, "log_diagnostic", lambda *args, **kwargs: None)
    monkeypatch.setattr(pipeline, "log_prompt", lambda *args, **kwargs: None)
    monkeypatch.setattr(pipeline, "_export_exam",
                        lambda *args, **kwargs: exported.update(results=args[5]) or root / "exam.json")

    class Logger:
        def __init__(self, *_): pass
        def write(self, *_args, **_kwargs): pass
        def finish(self, *_args): pass

    monkeypatch.setattr(pipeline, "ExamFileLogger", Logger)
    args = SimpleNamespace(inputs=[str(pdf)], out=str(root / "out"), book=[str(book.path)], yes=True,
                           subject="Tim mạch",
                           mode="sync", formula_mode="calc_only", no_ai_review=True, force=False,
                           retry_failed=False, dry_run=False, rebatch=False, sync_failed=False)

    assert pipeline.run(args, settings) == 1
    assert exported["results"]["Q1"]["status"] == "ai_only"
    assert exported["results"]["Q2"]["status"] == exported["results"]["Q3"]["status"] == "error"
    assert "insufficient_quota" in capsys.readouterr().out
    exam_statuses = [call_args[2] for call_args, _kwargs in logged
                     if len(call_args) > 2 and call_args[1] == "exam"]
    assert "error" in exam_statuses and "ok" not in exam_statuses


def test_openai_client_disables_untracked_sdk_retries(monkeypatch):
    calls = []

    def fake_openai(**kwargs):
        calls.append(kwargs)
        return object()

    monkeypatch.setattr(pipeline, "OpenAI", fake_openai)
    pipeline._new_openai_client()
    assert calls == [{"timeout": 180.0, "max_retries": 0}]


@pytest.mark.parametrize("rebatch", [False, True])
def test_force_with_finished_unresolved_cache_policy(monkeypatch, context, rebatch):
    from src.llm.exam_gpt import batch as batch_module

    root, book, settings = context
    pdf = root / "exam.pdf"
    pdf.write_bytes(b"pdf bytes")
    q1, q2 = _item("Q1", path=book.path), _item("Q2", path=book.path)
    file_key = pipeline.common.make_file_key(pdf)
    state_path = (root / ".cache" / "exam_gpt" / file_key
                  / pipeline.common.file_sha256(pdf) / "batch_state.json")
    state_path.parent.mkdir(parents=True)
    state_path.write_text(json.dumps({"status": "finished_unresolved"}), encoding="utf-8")
    searched, requested, captured = [], [], {}

    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setattr(pipeline, "save_pending_selection", lambda *args: None)
    monkeypatch.setattr(pipeline, "save_selection", lambda *args: None)
    monkeypatch.setattr(pipeline, "ensure_stores", lambda *args: [book])
    monkeypatch.setattr(pipeline, "ensure_ocr", lambda path: path)
    monkeypatch.setattr(pipeline, "_subject", lambda *args: ("tim-mach", "Tim mạch"))
    monkeypatch.setattr(pipeline, "preprocess_pdf", lambda *args, **kwargs: [q1.question, q2.question])
    monkeypatch.setattr(pipeline, "log_event", lambda *args, **kwargs: None)
    monkeypatch.setattr(pipeline, "log_diagnostic", lambda *args, **kwargs: None)
    monkeypatch.setattr(pipeline, "log_prompt", lambda *args, **kwargs: None)
    monkeypatch.setattr(pipeline, "search_grouped_questions",
                        lambda _client, grouped, *args, **kwargs:
                        searched.extend(question.id for question, _, _ in grouped)
                        or {question.id: q2.passages for question, _, _ in grouped})
    cached = {"group_id": 4, "answer": "A", "status": "ai_only", "hint": None,
              "formula_work": None, "explanation": "Cached", "textbook_excerpt": None,
              "note_ref": "Không có trích dẫn từ sách"}
    monkeypatch.setattr(pipeline, "load_result", lambda item, *args: cached if item.question.id == "Q1" else None)
    monkeypatch.setattr(pipeline, "run_batch", lambda _client, requests, *_args, **_kwargs:
                        requested.extend(item.question.id for req in requests for item in req.questions)
                        or batch_module.BatchOutcome({}, [batch_module.SyncCandidate(
                            "Q2", "BATCH_OUTPUT_MISSING", batch_module.RECOMMENDED, "thiếu")],
                            {"requests": 1, "pass_requests": 0}))
    monkeypatch.setattr(pipeline, "_export_exam",
                        lambda *args, **kwargs: captured.update(results=args[5]) or root / "exam.json")

    class Logger:
        def __init__(self, *_): pass
        def write(self, *_args, **_kwargs): pass
        def finish(self, *_args): pass

    monkeypatch.setattr(pipeline, "ExamFileLogger", Logger)
    args = SimpleNamespace(subject="Tim mạch", no_ai_review=True, force=True, retry_failed=False,
                           formula_mode="calc_only", dry_run=False, mode="batch", rebatch=rebatch,
                           sync_failed=False)
    pipeline._run_file(pdf, pdf, root / "output", args, settings, object(), [book.path])

    assert searched == (["Q1", "Q2"] if rebatch else ["Q2"])
    assert requested == (["Q1", "Q2"] if rebatch else ["Q2"])
    if rebatch:
        assert captured["results"]["Q1"]["status"] == "error"
    else:
        assert captured["results"]["Q1"] == cached
    assert captured["results"]["Q2"]["status"] == "error"


def test_sync_candidates_require_consent_and_skip_not_recommended(monkeypatch, context):
    from src.llm.exam_gpt import batch as batch_module

    _, book, settings = context
    items = [_item("Q1", path=book.path), _item("Q2", path=book.path)]
    outcome = batch_module.BatchOutcome(
        {}, [batch_module.SyncCandidate("Q1", "BATCH_API_ERROR", batch_module.RECOMMENDED, "tạm thời"),
             batch_module.SyncCandidate("Q2", "BATCH_API_ERROR", batch_module.NOT_RECOMMENDED, "cấu hình")],
        {})
    text = pipeline._format_batch_report(outcome)
    assert "BATCH DIAGNOSTIC REPORT" in text
    assert "NOT_RECOMMENDED" in text and "Sync candidates: 1 câu" in text
    monkeypatch.setattr(pipeline, "_can_prompt_for_sync", lambda: False)
    monkeypatch.setattr(pipeline, "log_event", lambda *args, **kwargs: None)
    results: dict = {}
    pipeline._handle_sync_candidates(outcome, items, SimpleNamespace(formula_mode="calc_only"),
                                     settings, [book], object(), results, {}, "exam")
    assert results["Q1"]["status"] == results["Q2"]["status"] == "error"
    assert "tạm thời" in results["Q1"]["explanation"]

    calls = []
    monkeypatch.setattr(pipeline, "solve_sync",
                        lambda client, singles, *args, **kwargs: calls.append(singles) or {
                            "Q1": {"group_id": 4, "answer": "A", "status": "ai_only", "hint": None,
                                   "formula_work": None, "explanation": "x",
                                   "textbook_excerpt": None, "note_ref": "x"}})
    results = {}
    pipeline._handle_sync_candidates(
        outcome, items, SimpleNamespace(formula_mode="calc_only", sync_failed=True),
        settings, [book], object(), results, {}, "exam")
    assert len(calls) == 1 and len(calls[0]) == 1
    assert results["Q1"]["status"] == "ai_only"
    assert results["Q2"]["status"] == "error"


def test_retrieval_keeps_soft_warnings_and_filters_hard(monkeypatch, context):
    root, book, _ = context
    chunks = [
        "| Ký hiệu | Vitamin | Vai trò |\n|---|---|---|\n| A | Retinol | Thị lực |\n| D | Calciferol | Xương |\n| E | Tocopherol | Chống oxy hóa |",
        "| Nhóm | Kháng nguyên |\n| A | A |\n| B | B |\n| AB | AB |\n| O | O |",
        "Tác giả A (2019) nghiên cứu.\nTác giả B (2018) báo cáo.",
        "Sinh lý bệnh viêm phổi rất phức tạp.\n\nTÀI LIỆU THAM KHẢO\n1. Bộ Y tế.",
        "CÂU HỎI TỰ LƯỢNG GIÁ\n1. Bệnh nhân nam",
        "Viêm phổi là nhiễm trùng nhu mô phổi.",
    ]

    def search(store_id, **kwargs):
        return SimpleNamespace(data=[SimpleNamespace(score=0.9,
                                                     content=[SimpleNamespace(text=chunk)])
                                     for chunk in chunks])

    client = SimpleNamespace(vector_stores=SimpleNamespace(search=search))
    question = _item("Q1").question
    passages = retrieval.search_question(client, question, [book], 5, force=True, file_key="exam")
    texts = [passage.text for passage in passages]
    assert "CÂU HỎI TỰ LƯỢNG GIÁ\n1. Bệnh nhân nam" not in texts
    for chunk in chunks[:-2]:
        assert chunk in texts, chunk
    assert "Viêm phổi là nhiễm trùng nhu mô phổi." in texts
    cached = json.loads(next((root / ".cache" / "exam_gpt" / "search_pool").glob("*.json"))
                        .read_text(encoding="utf-8"))["entries"]
    assert any(row["filter"] == retrieval.SOFT_WARNING for row in cached)
    assert any(row["filter"] == retrieval.HARD_FILTER for row in cached)
    diagnostics = (root / "logs" / "diagnostics" / "exam.jsonl").read_text(encoding="utf-8")
    assert "passage_filtered" in diagnostics and "TỰ LƯỢNG GIÁ" in diagnostics


def test_heading_index_is_cached_by_file_state(context):
    _, book, _ = context
    first = retrieval._book_index(book.path)
    second = retrieval._book_index(book.path)
    assert first is second
    assert retrieval.heading_for_quote(book.path, "Tim bơm máu đi khắp cơ thể.") == "sách.md > Chương Một"


def test_diagnostic_log_keeps_unknown_fields_and_redacts(monkeypatch, context):
    root, _, _ = context
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret-value")
    events.log_diagnostic("exam", "test_module", custom_field="giữ nguyên",
                          raw="sk-secret-value và AIza" + "x" * 30,
                          long_text="a" * 9000)
    record = json.loads((root / "logs" / "diagnostics" / "exam.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    assert record["custom_field"] == "giữ nguyên"
    assert record["module"] == "test_module" and record["input"] == "exam"
    assert record["run_id"]
    assert "sk-secret-value" not in json.dumps(record)
    assert "AIza" not in json.dumps(record)
    assert "truncated" in record["long_text"]


def test_jsonl_records_have_standard_diagnostic_fields(monkeypatch, context):
    root, _, _ = context
    events.log_event("exam", "solve", "error", message="API lỗi")
    events.log_diagnostic("exam", "solve", event="request_not_sent", code="REQUEST_NOT_SENT",
                          actual="bad", custom_field="keep")
    ordinary, diagnostic = [json.loads(line) for line in
                            (root / "logs" / "exam.events.jsonl").read_text(encoding="utf-8").splitlines()], \
                           [json.loads(line) for line in
                            (root / "logs" / "diagnostics" / "exam.jsonl").read_text(encoding="utf-8").splitlines()]
    required = {"question_id", "code", "actual", "expected", "action"}
    assert not required.intersection(ordinary[-1])
    assert required.issubset(diagnostic[-1])
    assert diagnostic[-1]["question_id"] is None and diagnostic[-1]["expected"] is None
    assert diagnostic[-1]["actual"] == "bad" and diagnostic[-1]["custom_field"] == "keep"
    assert diagnostic[-1]["severity"] == "ERROR"


def test_jsonl_serialization_and_stderr_errors_do_not_mask_original(monkeypatch, context):
    root, _, _ = context

    class BrokenStderr:
        def write(self, _text):
            raise RuntimeError("stderr unavailable")

    monkeypatch.setattr(events.sys, "stderr", BrokenStderr())
    with pytest.raises(RuntimeError, match="original failure"):
        try:
            raise RuntimeError("original failure")
        except RuntimeError:
            events._append_jsonl(root / "logs" / "broken.jsonl", {"unsupported": object()})
            raise
    assert (root / "logs" / "broken.jsonl").read_text(encoding="utf-8") == ""


def test_log_event_survives_orphan_lock_and_write_failure(monkeypatch, context):
    root, _, _ = context
    logs = root / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    (logs / ".exam.events.jsonl.lock").write_text("", encoding="utf-8")
    events.log_event("exam", "exam", "ok", message="x")
    assert (logs / "exam.events.jsonl").exists()
    monkeypatch.setattr(events, "cache_write_lock",
                        lambda path: (_ for _ in ()).throw(OSError("denied")))
    events.log_event("exam", "exam", "ok")
    events.log_diagnostic("exam", "test_module", message="x")
