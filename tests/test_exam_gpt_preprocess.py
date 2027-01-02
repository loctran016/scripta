import unicodedata
from contextlib import nullcontext
from types import SimpleNamespace
from types import SimpleNamespace

import pytest

from src.llm.exam_gpt import preprocess as p


def _question(**kwargs):
    fields = {"id": "Q1", "q_num": "1", "stem": "Bệnh nhân cần chọn thuốc", "options": ["A. aspirin", "B. insulin"], "hint_group": 6}
    fields.update(kwargs)
    return p.QuestionItem(**fields)


def test_clinical_vignette_with_short_drug_options_remains_short():
    q = _question(stem="Bệnh nhân " * 40)
    assert p.classify_question(q, 60, 12)[:2] == (6, "short")
    q.options = ["A. " + "thuốc " * 12, "B. " + "điều trị " * 12]
    assert p.classify_question(q, 60, 12)[:2] == (7, "long")
    q.has_image = True
    assert p.classify_question(q, 60, 12)[:2] == (8, "image")


@pytest.mark.parametrize("pages,expected", [(4, [(0, 4)]), (7, [(0, 7)]), (8, [(0, 4), (4, 8)]), (9, [(0, 4), (4, 8), (8, 9)]), (13, [(0, 4), (4, 8), (8, 12), (12, 13)])])
def test_review_page_groups(pages, expected):
    questions = [_question(id=f"Q{i}", start_page_idx=i, end_page_idx=i) for i in range(pages)]
    assert [(a, b) for a, b, _ in p._review_chunks(questions, pages)] == expected


def test_cross_page_question_assigned_to_group_where_it_begins():
    q = _question(start_page_idx=3, end_page_idx=4)
    assert p._review_chunks([q], 8) == [(0, 4, [q])]


@pytest.mark.parametrize("labels", ["ABCC", "ABC", "ABDCD"])
def test_validator_preserves_duplicate_label_content(labels):
    bodies = ["đỏ", "xanh", "vàng", "trắng", "tím"][:len(labels)]
    q = _question(stem="Chọn màu", options=[f"{letter}. {body}" for letter, body in zip(labels, bodies)])
    keep = bodies[:4]
    moved = bodies[4:]
    items = [{"q_num": "1", "stem": "Chọn màu", "options": [f"{letter}. {body}" for letter, body in zip("ABCD", keep)], "student_note": " ".join(moved), "group_id": 6}]
    clean, reason = p._validate_review_items(q, items)
    assert clean is not None, reason


def test_validator_rejects_invented_numbers_and_options():
    q = _question()
    for changed in (["A. thuốc thần kỳ", "B. insulin"], ["A. aspirin 123 mg", "B. insulin"]):
        clean, _ = p._validate_review_items(q, [{"q_num": "1", "stem": q.stem, "options": changed}])
        assert clean is None


def test_review_can_correct_image_flag_and_split_questions_inherit_it():
    q = _question(has_image=True)
    item = {"q_num": q.q_num, "stem": q.stem, "options": q.options,
            "student_note": q.student_note, "group_id": q.hint_group, "has_image": False}
    clean, reason = p._validate_review_items(q, [item])
    assert clean is not None, reason
    assert p._build_reviewed(q, clean)[0].has_image is False

    split_items = [
        {"q_num": "1", "stem": q.stem, "options": q.options,
         "student_note": "", "group_id": q.hint_group, "has_image": True},
        {"q_num": "2", "stem": q.stem, "options": q.options,
         "student_note": "", "group_id": q.hint_group, "has_image": True},
    ]
    assert [item.has_image for item in p._build_reviewed(q, split_items)] == [True, True]


def test_validator_rejects_extra_words_in_long_stem():
    q = _question(stem="Bệnh nhân được khám và theo dõi " * 12)
    clean, _ = p._validate_review_items(q, [{"q_num": "1", "stem": q.stem + "kháng sinh", "options": q.options}])
    assert clean is None


def test_corrected_option_labels_preserve_highlighted_answer():
    q = _question(options=["A. đỏ", "B. xanh", "C. vàng", "C. trắng"], raw_key="C", colored_opt_idx=[3])
    clean, reason = p._validate_review_items(q, [{"stem": q.stem, "options": ["A. đỏ", "B. xanh", "C. vàng", "D. trắng"]}])
    assert clean is not None, reason
    assert p._build_reviewed(q, clean)[0].raw_key == "D"


def test_review_client_sets_http_timeout(monkeypatch):
    from google import genai
    seen = {}
    class FakeClient:
        def __init__(self, **kwargs):
            seen.update(kwargs)
            self.models = self
        def generate_content(self, **kwargs):
            return SimpleNamespace(text="{}")
    monkeypatch.setattr(genai, "Client", FakeClient)
    assert p._request_review_model("prompt", "câu hỏi", [], "model", "secret") == "{}"
    assert seen["http_options"].timeout == 240_000
    assert p._gemini_error_code(TimeoutError()) == "timeout"


def test_timeout_is_retryable(monkeypatch, capsys):
    attempts = []
    def request(*args):
        attempts.append(1)
        if len(attempts) == 1:
            raise TimeoutError()
        return "{}"
    monkeypatch.setattr(p, "_request_review_model", request)
    monkeypatch.setattr(p.time, "sleep", lambda _: None)
    assert p._call_review_model("p", "u", [], "model", ["secret"], "") == "{}"
    assert len(attempts) == 2
    assert "lỗi gọi API (timeout)" in capsys.readouterr().out


def test_successful_review_is_kept_after_deadline(monkeypatch):
    times = iter((0.0, 2.0))
    monkeypatch.setattr(p.time, "monotonic", lambda: next(times))
    monkeypatch.setattr(p, "_request_review_model", lambda *args: "{}")

    assert p._call_review_model("p", "u", [], "model", ["key"], deadline=1.0) == "{}"


def test_retry_limit_exhaustion_raises_api_error(monkeypatch):
    monkeypatch.setenv("EXAM_GPT_REVIEW_MAX_ATTEMPTS", "2")
    calls, sleeps = [], []
    monkeypatch.setattr(p.time, "sleep", sleeps.append)
    monkeypatch.setattr(p, "_request_review_model", lambda *args: calls.append(args[3]) or (_ for _ in ()).throw(TimeoutError()))
    with pytest.raises(p._ReviewAPIError, match="timeout"):
        p._call_review_model("p", "u", [], "primary", ["k"])
    assert calls == ["primary", "primary"]
    assert sleeps == [5.0]


def test_ocr_does_not_rewrite_pdf_with_text(monkeypatch, tmp_path):
    path = tmp_path / "đề.pdf"
    path.write_bytes(b"original")
    monkeypatch.setattr(p, "inspect_pdf", lambda _: SimpleNamespace(error="", pages_with_text=1))
    monkeypatch.setattr(p.subprocess, "run", lambda *args, **kwargs: pytest.fail("OCR không được chạy"))
    assert p.ensure_ocr(path) == path
    assert path.read_bytes() == b"original"


def test_preprocess_hashes_after_ocr(monkeypatch, tmp_path):
    path = tmp_path / "exam.pdf"
    calls = []
    monkeypatch.setattr(p, "ensure_ocr", lambda source: calls.append("ocr") or path)
    monkeypatch.setattr(p, "_pdf_digest", lambda source: calls.append("hash") or "abc")
    monkeypatch.setattr(p, "open_pdf", lambda source: nullcontext(object()))
    monkeypatch.setattr(p, "_extract_clean_lines", lambda doc: [])
    monkeypatch.setattr(p, "parse_questions", lambda *args, **kwargs: [])
    assert p.preprocess_pdf(path, ai_review=False) == []
    assert calls == ["ocr", "hash"]


def test_dry_classify_preprocess_skips_ocr_and_marks_duplicate_options(monkeypatch, tmp_path):
    path = tmp_path / "exam.pdf"
    path.write_bytes(b"pdf")
    question = _question(options=["A. aspirin", "B. aspirin", "C. insulin", "D. insulin"])
    monkeypatch.setattr(p, "ensure_ocr", lambda _: pytest.fail("không được OCR"))
    monkeypatch.setattr(p, "_pdf_digest", lambda _: "hash")
    monkeypatch.setattr(p, "open_pdf", lambda _: nullcontext(object()))
    monkeypatch.setattr(p, "_extract_clean_lines", lambda _: [])
    monkeypatch.setattr(p, "parse_questions", lambda *args, **kwargs: [question])
    result = p.preprocess_pdf(path, ai_review=False, allow_ocr=False)
    assert result[0].options == ["A. aspirin", "B. đáp án trùng với A", "C. insulin", "D. đáp án trùng với C"]
    assert result[0].reviewed


def test_invalid_review_keeps_original_without_fallback(monkeypatch):
    import json
    q = _question()
    calls = []
    def call(prompt, user, files, model, keys, fallback_model=None, **kwargs):
        calls.append((model, kwargs.get("role")))
        return json.dumps({"fixes": [{"source_id": q.id, "items": [
            {"stem": q.stem, "options": q.options, "group_id": 7}]}]})
    monkeypatch.setattr(p, "_call_review_model", call)
    result = p._review_one_chunk([q], [], "first", "fallback", ["test"])
    assert calls == [("first", "chính")]
    assert result == [q]
    assert not result[0].reviewed


def test_review_matches_bare_qnum_when_source_id_is_not_question_id(monkeypatch):
    import json
    q = _question(id="Q7_6", q_num="7", hint_group=1)
    def call(prompt, user, files, model, keys, **kwargs):
        return json.dumps({"fixes": [{"source_id": "7", "items": [
            {"stem": q.stem, "options": q.options, "group_id": 6}]}]})
    monkeypatch.setattr(p, "_call_review_model", call)
    result = p._review_one_chunk([q], [], "first", "fallback", ["test"])
    assert result[0].reviewed and result[0].hint_group == 6


def test_review_without_change_is_cached_and_not_called_again(monkeypatch, tmp_path):
    import json

    monkeypatch.setattr(p.common, "ROOT_DIR", tmp_path)
    monkeypatch.setenv("GEMINI_API_KEYS", "test")
    pdf = tmp_path / "exam.pdf"
    pdf.write_bytes(b"pdf")
    calls = []
    q = _question()
    def call(prompt, user, files, model, keys, **kwargs):
        calls.append(1)
        return json.dumps({"fixes": [{"source_id": q.id, "items": [
            {"q_num": q.q_num, "stem": q.stem, "options": q.options,
             "student_note": q.student_note, "group_id": q.hint_group}]}]})
    monkeypatch.setattr(p, "_call_review_model", call)
    class Doc:
        def __len__(self):
            return 1
    first = p.review_questions_with_ai([q], Doc(), pdf, source_hash="abc")
    assert first == [p.replace(q, reviewed=True)]
    cache = json.loads(p._review_cache_path(pdf, "abc").read_text(encoding="utf-8"))
    assert cache["questions"][q.id]["items"] == []
    second = p.review_questions_with_ai([q], Doc(), pdf, source_hash="abc")
    assert second == first
    assert len(calls) == 1


def test_review_with_no_usable_fixes_is_not_cached(monkeypatch, tmp_path):
    import json

    monkeypatch.setattr(p.common, "ROOT_DIR", tmp_path)
    monkeypatch.setenv("GEMINI_API_KEYS", "test")
    pdf = tmp_path / "exam.pdf"
    pdf.write_bytes(b"pdf")
    calls = []
    def call(prompt, user, files, model, keys, **kwargs):
        calls.append(1)
        return json.dumps({"fixes": []})
    monkeypatch.setattr(p, "_call_review_model", call)
    class Doc:
        def __len__(self):
            return 1
    q = _question(reviewed=True)
    assert p.review_questions_with_ai([q], Doc(), pdf, source_hash="abc") == [q]
    assert p.review_questions_with_ai([q], Doc(), pdf, source_hash="abc") == [q]
    assert len(calls) == 2
    cache_path = p._review_cache_path(pdf, "abc")
    assert not cache_path.exists()


def test_review_failure_is_not_cached_so_next_run_retries(monkeypatch, tmp_path):
    monkeypatch.setattr(p.common, "ROOT_DIR", tmp_path)
    monkeypatch.setenv("GEMINI_API_KEYS", "test")
    pdf = tmp_path / "exam.pdf"
    pdf.write_bytes(b"pdf")
    calls = []
    def review(*args, **kwargs):
        calls.append(1)
        raise p._ReviewBudgetExceeded("hết ngân sách")
    monkeypatch.setattr(p, "_review_one_chunk", review)
    class Doc:
        def __len__(self):
            return 1
    q = _question()
    assert p.review_questions_with_ai([q], Doc(), pdf, source_hash="abc") == [q]
    assert p.review_questions_with_ai([q], Doc(), pdf, source_hash="abc") == [q]
    assert len(calls) == 2


def test_exhausted_primary_uses_fallback_model(monkeypatch):
    import json
    q = _question()
    attempts = []
    def call(prompt, user, files, model, keys, **kwargs):
        attempts.append((model, kwargs["role"]))
        if model == "primary":
            raise p._ReviewAPIError("503")
        return json.dumps({"fixes": [{"source_id": q.id, "items": [
            {"stem": q.stem, "options": q.options, "group_id": 6}]}]})
    monkeypatch.setattr(p, "_call_review_model", call)
    result = p._review_one_chunk([q], [], "primary", "fallback", ["test"])
    assert attempts == [("primary", "chính"), ("fallback", "dự phòng")]
    assert result[0].hint_group == 6


def test_fallback_model_gets_its_own_time_budget(monkeypatch):
    import json
    q = _question()
    times = iter((100.0, 110.0))
    deadlines = []

    def call(prompt, user, files, model, keys, **kwargs):
        deadlines.append((model, kwargs["deadline"]))
        if model == "primary":
            raise p._ReviewBudgetExceeded()
        return json.dumps({"fixes": [{"source_id": q.id, "items": [
            {"stem": q.stem, "options": q.options, "group_id": 6}]}]})

    monkeypatch.setattr(p, "render_prompt", lambda *_: "prompt")
    monkeypatch.setattr(p, "_review_chunk_budget", lambda: 1.0)
    monkeypatch.setattr(p.time, "monotonic", lambda: next(times))
    monkeypatch.setattr(p, "_call_review_model", call)

    result = p._review_one_chunk([q], [], "primary", "fallback", ["test"])

    assert [model for model, _ in deadlines] == ["primary", "fallback"]
    assert [deadline for _, deadline in deadlines] == [101.0, 111.0]
    assert result[0].hint_group == 6


def test_chunk_budget_exhaustion_keeps_original_group(monkeypatch, tmp_path):
    import json
    monkeypatch.setattr(p.common, "ROOT_DIR", tmp_path)
    monkeypatch.setenv("GEMINI_API_KEYS", "test")
    monkeypatch.setenv("EXAM_GPT_REVIEW_CHUNK_BUDGET_SEC", "0.001")
    pdf = tmp_path / "exam.pdf"
    pdf.write_bytes(b"pdf")
    monkeypatch.setattr(p, "split_pdf_chunks", lambda *args, **kwargs: [pdf])
    class Doc:
        def __len__(self):
            return 1
    q = _question()
    monkeypatch.setattr(p.time, "monotonic", lambda: 10.0)
    monkeypatch.setattr(p, "_review_one_chunk", lambda *args, **kwargs: (_ for _ in ()).throw(p._ReviewBudgetExceeded()))
    assert p.review_questions_with_ai([q], Doc(), pdf, source_hash="hash") == [q]


def test_cross_page_overlap_and_resume_cache(monkeypatch, tmp_path):
    monkeypatch.setattr(p.common, "ROOT_DIR", tmp_path)
    monkeypatch.setenv("GEMINI_API_KEYS", "test")
    pdf = tmp_path / "exam.pdf"
    pdf.write_bytes(b"pdf")
    parts = [tmp_path / "first.pdf", tmp_path / "second.pdf"]
    for part in parts:
        part.write_bytes(b"part")
    monkeypatch.setattr(p, "split_pdf_chunks", lambda *args, **kwargs: parts)
    class Page:
        def get_pixmap(self, **kwargs):
            return SimpleNamespace(tobytes=lambda fmt: b"overlap")
    class Doc:
        def __len__(self):
            return 8
        def __getitem__(self, index):
            assert index == 4
            return Page()
    calls = []
    def review(chunk, files, *args, **kwargs):
        calls.append(files)
        kwargs["successful_ids"].update(item.id for item in chunk)
        return [p.replace(chunk[0], reviewed=True)] if chunk else chunk
    monkeypatch.setattr(p, "_review_one_chunk", review)
    q = _question(start_page_idx=3, end_page_idx=4)
    first = p.review_questions_with_ai([q], Doc(), pdf, source_hash="abc")
    assert first[0].id == q.id and first[0].reviewed
    assert [mime for _, mime in calls[0]] == ["application/pdf", "image/png"]
    second = p.review_questions_with_ai([q], Doc(), pdf, source_hash="abc")
    assert second[0].id == q.id and second[0].reviewed
    assert len(calls) == 1


def test_question_start_regex_does_not_split_decimals():
    assert not p.Q_START_RE.match("2,5 ml/phút là tốc độ truyền")
    assert not p.Q_START_RE.match("1.5 mg/kg mỗi 8 giờ")
    assert not p.Q_START_RE.match("1. 5 mg/kg mỗi 8 giờ")
    assert p.Q_START_RE.match("Câu 1: Bệnh nhân nam")
    assert p.Q_START_RE.match("Câu 1:Bệnh nhân nam")
    assert p.Q_START_RE.match("12. Viêm phổi")
    assert p.Q_START_RE.match("12.Viêm phổi")
    assert p.Q_START_RE.match("12, Viêm phổi")
    assert p.Q_START_RE.match("Câu 3,Bệnh nhân")
    assert not p.Q_START_RE.match("2,5 ml mỗi 8 giờ")
    assert p.Q_START_RE.match("1:Bệnh nhân nam")


def test_default_group_is_logged(monkeypatch, tmp_path):
    import json
    monkeypatch.setattr(p.common, "ROOT_DIR", tmp_path)
    q = _question(hint_group=9)
    assert p.classify_question(q, 60, 12, file_key="exam")[:2] == (4, "short")
    record = json.loads((tmp_path / "logs" / "diagnostics" / "exam.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    assert record["code"] == "GROUP_DEFAULTED"
    assert record["question_id"] == "Q1"
    assert record["assigned_group"] == 4


def test_review_keeps_valid_correction_when_other_question_invalid(monkeypatch):
    import json
    q1 = _question(id="Q1", q_num="1")
    q2 = _question(id="Q2", q_num="2", stem="Bệnh nhân cần chọn thuốc khác")
    calls = []

    def call(prompt, user, files, model, keys, **kwargs):
        calls.append(model)
        return json.dumps({"fixes": [
            {"source_id": "Q1", "items": [{"stem": q1.stem, "options": q1.options, "group_id": 6}]},
            {"source_id": "Q2", "items": [{"stem": q2.stem, "options": q2.options, "group_id": 7}]},
        ]})

    monkeypatch.setattr(p, "_call_review_model", call)
    result = p._review_one_chunk([q1, q2], [], "first", "fallback", ["test"])
    assert calls == ["first"]
    by_id = {item.id: item for item in result}
    assert by_id["Q1"].reviewed and by_id["Q1"].hint_group == 6
    assert by_id["Q2"] == q2 and not by_id["Q2"].reviewed


def test_review_ignores_unhashable_and_nonstring_source_ids_without_fallback(monkeypatch, tmp_path):
    import json

    monkeypatch.setattr(p.common, "ROOT_DIR", tmp_path)
    q1 = _question(id="Q1", q_num="1")
    q2 = _question(id="Q2", q_num="2", stem="Bệnh nhân cần chọn thuốc khác")
    calls = []

    def call(prompt, user, files, model, keys, **kwargs):
        calls.append(model)
        return json.dumps({"fixes": [
            "not an object",
            {"source_id": {"bad": "dict"}, "items": []},
            {"source_id": ["bad", "list"], "items": []},
            {"source_id": 12, "items": []},
            {"source_id": "Q1", "items": [{"stem": q1.stem, "options": q1.options, "group_id": 6}]},
            {"source_id": "Q2", "items": [{"stem": q2.stem, "options": q2.options, "group_id": 5}]},
        ]})

    monkeypatch.setattr(p, "_call_review_model", call)
    result = p._review_one_chunk([q1, q2], [], "primary", "fallback", ["test"], file_key="exam")
    assert calls == ["primary"]
    assert {item.id: item.hint_group for item in result} == {"Q1": 6, "Q2": 5}
    records = [json.loads(line) for line in
               (tmp_path / "logs" / "diagnostics" / "exam.jsonl").read_text(encoding="utf-8").splitlines()]
    invalid_ids = [record["raw_id"] for record in records if record.get("code") == "REVIEW_INVALID_SOURCE_ID"]
    assert invalid_ids == [{"bad": "dict"}, ["bad", "list"], 12]
    assert any(record.get("code") == "REVIEW_ITEM_INVALID" for record in records)


def test_ocr_timeout_logs_diagnostic_and_preserves_source(monkeypatch, tmp_path):
    import json
    from src.ingest import ocr_pdfs

    source = tmp_path / "exam.pdf"
    source.write_bytes(b"original PDF")
    monkeypatch.setattr(p.common, "ROOT_DIR", tmp_path)
    monkeypatch.setattr(p, "inspect_pdf", lambda _: SimpleNamespace(error="", pages_with_text=0))
    monkeypatch.setattr(ocr_pdfs, "ocr_command", lambda: ["ocr"])

    def timeout(*args, **kwargs):
        raise p.subprocess.TimeoutExpired(args[0], kwargs["timeout"])

    monkeypatch.setattr(p.subprocess, "run", timeout)
    assert p.ensure_ocr(source) == source
    assert source.read_bytes() == b"original PDF"
    record = json.loads((tmp_path / "logs" / "diagnostics" /
                         f"{p.common.make_file_key(source)}.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    assert record["code"] == "OCR_TIMEOUT"
    assert "quá thời gian" in record["reason"].casefold()
    assert "giữ nguyên PDF gốc" in record["action"]
    assert record["severity"] == "WARNING"


def test_review_cache_keeps_split_question(monkeypatch, tmp_path):
    monkeypatch.setattr(p.common, "ROOT_DIR", tmp_path)
    monkeypatch.setenv("GEMINI_API_KEYS", "test")
    pdf = tmp_path / "exam.pdf"
    pdf.write_bytes(b"pdf")

    class Doc:
        def __len__(self):
            return 1

    q = _question()
    split = p.replace(q, id="Q1_s2", stem=q.stem + " phần 2", reviewed=True)
    calls = []

    def review(chunk, files, *args, **kwargs):
        calls.append(1)
        kwargs["successful_ids"].update(item.id for item in chunk)
        return [p.replace(q, reviewed=True), split]

    monkeypatch.setattr(p, "_review_one_chunk", review)
    first = p.review_questions_with_ai([q], Doc(), pdf, source_hash="h")
    assert [item.id for item in first] == ["Q1", "Q1_s2"]
    second = p.review_questions_with_ai([q], Doc(), pdf, source_hash="h")
    assert [item.id for item in second] == ["Q1", "Q1_s2"]
    assert len(calls) == 1


def test_manual_review_saves_edits_and_reuses_them(monkeypatch, tmp_path):
    import json

    monkeypatch.setattr(p.common, "ROOT_DIR", tmp_path)
    pdf = tmp_path / "exam.pdf"
    pdf.write_bytes(b"pdf")
    q = _question()
    opened = []

    def edit(path):
        opened.append(1)
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["questions"][0]["stem"] = "Bệnh nhân cần chọn thuốc (đã sửa)"
        payload["_internal"]["Q1"]["has_image"] = True
        payload["_internal"]["Q1"]["page_idx"] = 2
        path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    monkeypatch.setattr(p, "_open_editor", edit)
    first = p.manual_review_questions([q], pdf, source_hash="h", enabled=True)
    assert first[0].stem == "Bệnh nhân cần chọn thuốc (đã sửa)"
    assert first[0].has_image
    assert first[0].page_idx == 2
    assert len(opened) == 1
    second = p.manual_review_questions([q], pdf, source_hash="h", enabled=True)
    assert second[0].stem == first[0].stem
    assert len(opened) == 1
    p.manual_review_questions([q], pdf, source_hash="h", enabled=True, force=True)
    assert len(opened) == 2


def test_open_manual_review_prefers_zed_and_logs_full_path(monkeypatch, tmp_path, capsys):
    path = tmp_path / "folder with spaces" / "review file.json"
    calls = []
    monkeypatch.setattr(
        p.subprocess, "Popen",
        lambda args: calls.append(args) or SimpleNamespace(poll=lambda: None),
    )
    diagnostics = []
    monkeypatch.setattr(
        p, "log_diagnostic",
        lambda file_key, module, **fields: diagnostics.append((file_key, module, fields)))

    assert p.open_manual_review(path)

    assert calls == [["zed", str(path)]]
    assert diagnostics[0][2]["path"] == str(path)
    output = capsys.readouterr().out
    assert "review file.json" in output
    assert str(path) not in output


@pytest.mark.parametrize(
    ("system", "release", "expected_command"),
    [
        ("Windows", "", "explorer.exe"),
        ("Darwin", "", "open"),
        ("Linux", "", "xdg-open"),
    ],
)
def test_open_manual_review_uses_native_file_manager(
    monkeypatch, tmp_path, system, release, expected_command,
):
    path = tmp_path / "folder with spaces" / "review file.json"
    monkeypatch.setattr(p.subprocess, "Popen", lambda *_: (_ for _ in ()).throw(OSError()))
    monkeypatch.setattr(p.platform, "system", lambda: system)
    monkeypatch.setattr(p.platform, "release", lambda: release)
    monkeypatch.setenv("DISPLAY", ":0")
    calls = []
    monkeypatch.setattr(
        p.subprocess, "run",
        lambda args, **kwargs: calls.append((args, kwargs)) or SimpleNamespace(returncode=0),
    )
    monkeypatch.setattr(p, "log_diagnostic", lambda *_args, **_kwargs: None)

    assert p.open_manual_review(path)

    assert calls == [
        ([expected_command, str(path.parent)], {"timeout": 5, "check": False})
    ]


def test_open_manual_review_converts_wsl_path_and_falls_back_if_conversion_fails(
    monkeypatch, tmp_path,
):
    path = tmp_path / "folder with spaces" / "review file.json"
    monkeypatch.setattr(p.subprocess, "Popen", lambda *_: (_ for _ in ()).throw(OSError()))
    monkeypatch.setattr(p.platform, "system", lambda: "Linux")
    monkeypatch.setattr(p.platform, "release", lambda: "5.15.90-microsoft-standard-WSL2")
    monkeypatch.setattr(p, "log_diagnostic", lambda *_args, **_kwargs: None)
    calls = []

    def run(args, **kwargs):
        calls.append((args, kwargs))
        if args[0] == "wslpath":
            return SimpleNamespace(returncode=0, stdout="C:\\folder with spaces\n")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(p.subprocess, "run", run)
    assert p.open_manual_review(path)
    assert calls[0][0] == ["wslpath", "-w", str(path.parent)]
    assert calls[1][0] == ["explorer.exe", "C:\\folder with spaces"]
    assert calls[1][1]["timeout"] == 5

    calls.clear()

    def failed_conversion(args, **kwargs):
        calls.append((args, kwargs))
        if args[0] == "wslpath":
            return SimpleNamespace(returncode=1, stdout="")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(p.subprocess, "run", failed_conversion)
    assert p.open_manual_review(path)
    assert calls[1][0] == ["explorer.exe", str(path.parent)]


def test_open_manual_review_skips_headless_linux_and_prints_relative_path(
    monkeypatch, tmp_path, capsys,
):
    path = tmp_path / "folder with spaces" / "review file.json"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(p.subprocess, "Popen", lambda *_: (_ for _ in ()).throw(FileNotFoundError()))
    monkeypatch.setattr(p.platform, "system", lambda: "Linux")
    monkeypatch.setattr(p.platform, "release", lambda: "linux")
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    run_calls = []
    monkeypatch.setattr(p.subprocess, "run", lambda *args, **kwargs: run_calls.append(args))
    monkeypatch.setattr(p, "log_diagnostic", lambda *_args, **_kwargs: None)

    assert not p.open_manual_review(path)

    assert not run_calls
    output = capsys.readouterr().out
    assert p.os.path.relpath(path, p.os.getcwd()) in output
    assert "review file.json" in output
    assert str(path) not in output


def test_open_manual_review_falls_back_after_file_manager_error(monkeypatch, tmp_path):
    path = tmp_path / "exam.pdf"
    monkeypatch.setattr(p.subprocess, "Popen", lambda *_: (_ for _ in ()).throw(OSError()))
    monkeypatch.setattr(p.platform, "system", lambda: "Windows")
    monkeypatch.setattr(p.platform, "release", lambda: "")
    monkeypatch.setattr(
        p.subprocess, "run",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(p.subprocess.TimeoutExpired("explorer.exe", 5)),
    )
    monkeypatch.setattr(p, "log_diagnostic", lambda *_args, **_kwargs: None)

    assert not p.open_manual_review(path)


def test_open_manual_review_falls_back_when_zed_exits_unsuccessfully(monkeypatch, tmp_path):
    path = tmp_path / "exam.pdf"
    monkeypatch.setattr(
        p.subprocess, "Popen", lambda *_: SimpleNamespace(poll=lambda: 1))
    monkeypatch.setattr(p.platform, "system", lambda: "Windows")
    monkeypatch.setattr(p.platform, "release", lambda: "")
    calls = []
    monkeypatch.setattr(
        p.subprocess, "run",
        lambda args, **kwargs: calls.append(args) or SimpleNamespace(returncode=0),
    )
    monkeypatch.setattr(p, "log_diagnostic", lambda *_args, **_kwargs: None)

    assert p.open_manual_review(path)
    assert calls == [["explorer.exe", str(path.parent)]]


def test_manual_review_skips_without_interaction(monkeypatch, tmp_path):
    monkeypatch.setattr(p.common, "ROOT_DIR", tmp_path)
    pdf = tmp_path / "exam.pdf"
    pdf.write_bytes(b"pdf")
    q = _question()
    assert p.manual_review_questions([q], pdf, source_hash="h", enabled=False) == [q]
    assert not p._manual_cache_path(pdf, "h").exists()


def test_manual_review_rejects_invalid_file_after_three_tries(monkeypatch, tmp_path):
    import json

    monkeypatch.setattr(p.common, "ROOT_DIR", tmp_path)
    monkeypatch.setattr(p.questionary, "text", lambda *_: SimpleNamespace(ask=lambda: ""))
    pdf = tmp_path / "exam.pdf"
    pdf.write_bytes(b"pdf")
    q = _question()

    def edit(path):
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["questions"][0]["options"] = ["A."]
        path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    monkeypatch.setattr(p, "_open_editor", edit)
    with pytest.raises(ValueError, match="không hợp lệ sau 3 lần thử"):
        p.manual_review_questions([q], pdf, source_hash="h", enabled=True)


def test_manual_review_normalizes_edits_to_nfc(monkeypatch, tmp_path):
    import json

    monkeypatch.setattr(p.common, "ROOT_DIR", tmp_path)
    pdf = tmp_path / "exam.pdf"
    pdf.write_bytes(b"pdf")
    q = _question()
    decomposed = unicodedata.normalize("NFD", "Bệnh nhân cần chọn thuốc")

    def edit(path):
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["questions"][0]["stem"] = decomposed
        path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    monkeypatch.setattr(p, "_open_editor", edit)
    result = p.manual_review_questions([q], pdf, source_hash="h", enabled=True)
    assert result[0].stem == "Bệnh nhân cần chọn thuốc"


def test_manual_review_stops_after_three_deletions(monkeypatch, tmp_path):
    monkeypatch.setattr(p.common, "ROOT_DIR", tmp_path)
    pdf = tmp_path / "exam.pdf"
    pdf.write_bytes(b"pdf")
    q = _question()

    def remove(path):
        path.unlink()

    monkeypatch.setattr(p, "_open_editor", remove)
    with pytest.raises(ValueError, match="không hợp lệ sau 3 lần thử"):
        p.manual_review_questions([q], pdf, source_hash="h", enabled=True)


def test_manual_review_path_is_not_scoped_by_pdf_hash(monkeypatch, tmp_path):
    monkeypatch.setattr(p.common, "ROOT_DIR", tmp_path)
    pdf = tmp_path / "exam.pdf"
    assert p._manual_cache_path(pdf, "source-hash") == (
        tmp_path / ".cache" / "exam_gpt" / p.common.make_file_key(pdf) / "manual_review.json"
    )


def test_preprocess_reuses_valid_manual_file_before_ocr(monkeypatch, tmp_path):
    monkeypatch.setattr(p.common, "ROOT_DIR", tmp_path)
    pdf = tmp_path / "exam.pdf"
    pdf.write_bytes(b"pdf")
    q = _question(has_image=True, image_path="image.png", bucket="clinical",
                  page_idx=2, start_page_idx=1, end_page_idx=3, page_has_img=True)
    manual_path = p._manual_cache_path(pdf)
    p._write_manual_file(manual_path, "fingerprint", [q], source_hash="hash")
    monkeypatch.setattr(p, "ensure_ocr", lambda *_: pytest.fail("reuse must skip OCR"))
    monkeypatch.setattr(p, "_pdf_digest", lambda *_: pytest.fail("reuse must skip hashing"))

    class Pixmap:
        def tobytes(self, _format):
            return b"page-png"

        def save(self, path):
            p.Path(path).write_bytes(b"page-png")

    class Doc:
        def __len__(self):
            return 4

        def __getitem__(self, _index):
            return SimpleNamespace(get_pixmap=lambda dpi: Pixmap())

    monkeypatch.setattr(p, "DEFAULT_IMG_DIR", tmp_path / ".cache" / "exam_gpt" / "images")
    monkeypatch.setattr(p, "open_pdf", lambda _: nullcontext(Doc()))
    result = p.preprocess_pdf(pdf, manual_review=False)

    assert result[0].stem == q.stem
    file_key = p.common.make_file_key(pdf)
    assert result[0].has_image
    assert result[0].image_path == (
        f".cache/exam_gpt/images/{file_key}/{file_key}_Q1_p3.png"
    )
    assert (result[0].bucket, result[0].page_idx, result[0].start_page_idx,
            result[0].end_page_idx, result[0].page_has_img) == (
                "clinical", 2, 1, 3, True)


def test_invalid_manual_file_is_not_backed_up_when_user_creates_new(monkeypatch, tmp_path):
    monkeypatch.setattr(p.common, "ROOT_DIR", tmp_path)
    pdf = tmp_path / "exam.pdf"
    pdf.write_bytes(b"pdf")
    path = p._manual_cache_path(pdf)
    p._write_manual_file(path, "fingerprint", [_question()], source_hash="hash")
    payload = __import__("json").loads(path.read_text(encoding="utf-8"))
    payload["questions"][0]["raw_key"] = "E"
    path.write_text(__import__("json").dumps(payload), encoding="utf-8")
    monkeypatch.setattr(p.questionary, "confirm", lambda *a, **kw: SimpleNamespace(ask=lambda: True))

    assert p._load_existing_manual(pdf, enabled=True, force=False) is None
    assert path.exists()
    assert not list(path.parent.glob("manual_review.before.*.json"))


def test_interactive_manual_reuse_and_timestamped_backup(monkeypatch, tmp_path):
    monkeypatch.setattr(p.common, "ROOT_DIR", tmp_path)
    pdf = tmp_path / "exam.pdf"
    pdf.write_bytes(b"pdf")
    path = p._manual_cache_path(pdf)
    p._write_manual_file(path, "fingerprint", [_question()], source_hash="hash")

    monkeypatch.setattr(p.questionary, "confirm", lambda *a, **kw: SimpleNamespace(ask=lambda: True))
    assert p._load_existing_manual(pdf, enabled=True, force=False)[0].id == "Q1"
    assert path.exists()

    monkeypatch.setattr(p.questionary, "confirm", lambda *a, **kw: SimpleNamespace(ask=lambda: False))
    assert p._load_existing_manual(pdf, enabled=True, force=False) is None
    assert not path.exists()
    backups = list(path.parent.glob("manual_review.before.*.json"))
    assert len(backups) == 1


def test_noninteractive_invalid_manual_is_preserved(monkeypatch, tmp_path):
    import json

    monkeypatch.setattr(p.common, "ROOT_DIR", tmp_path)
    pdf = tmp_path / "exam.pdf"
    pdf.write_bytes(b"pdf")
    path = p._manual_cache_path(pdf)
    p._write_manual_file(path, "fingerprint", [_question()], source_hash="hash")
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["questions"][0]["raw_key"] = "E"
    path.write_text(json.dumps(payload), encoding="utf-8")
    original = path.read_bytes()
    monkeypatch.setattr(p, "_pdf_digest", lambda _: "hash")
    monkeypatch.setattr(p, "open_pdf", lambda _: nullcontext(object()))
    monkeypatch.setattr(p, "_extract_clean_lines", lambda _: [])
    monkeypatch.setattr(p, "parse_questions", lambda *args, **kwargs: [])

    assert p.preprocess_pdf(pdf, ai_review=False, allow_ocr=False, manual_review=False) == []
    assert path.read_bytes() == original


def test_manual_review_writes_full_metadata_and_raw_snapshot(monkeypatch, tmp_path):
    import json

    monkeypatch.setattr(p.common, "ROOT_DIR", tmp_path)
    pdf = tmp_path / "exam.pdf"
    pdf.write_bytes(b"pdf")
    q = _question()
    monkeypatch.setattr(p, "_pdf_digest", lambda _: "sha")
    monkeypatch.setattr(p, "open_pdf", lambda _: nullcontext(object()))
    monkeypatch.setattr(p, "_extract_clean_lines", lambda _: [])
    monkeypatch.setattr(p, "parse_questions", lambda *args, **kwargs: [q])
    monkeypatch.setattr(p, "_open_editor", lambda _: None)

    result = p.preprocess_pdf(pdf, ai_review=False, allow_ocr=False, manual_review=True)

    path = p._manual_cache_path(pdf)
    manual = json.loads(path.read_text(encoding="utf-8"))
    raw = json.loads(path.with_name("raw_result.json").read_text(encoding="utf-8"))
    assert result[0].stem == q.stem
    assert isinstance(manual["_huong_dan"], dict)
    assert set(manual["_huong_dan"]) == {
        "muc_dich", "nguyen_tac", "loi_thuong_gap", "quy_tac_field",
        "hinh_anh", "quy_trinh", "vi_du_dung", "vi_du_sai",
    }
    assert manual["_huong_dan"]["quy_tac_field"]["has_image"]
    assert "file_key" in manual["_huong_dan"]["hinh_anh"]["quy_uoc_ten_file"]
    assert manual["meta"]["source_hash"] == "sha"
    assert manual["_internal"][q.id]["bucket"] == q.bucket
    assert raw["questions"] == manual["questions"]


def test_final_image_snapshots_are_unique_for_questions_on_same_page(monkeypatch, tmp_path):
    monkeypatch.setattr(p.common, "ROOT_DIR", tmp_path)

    class Pixmap:
        def tobytes(self, _format):
            return b"same-page"

        def save(self, path):
            p.Path(path).write_bytes(b"same-page")

    class Doc:
        def __len__(self):
            return 2

        def __getitem__(self, index):
            return SimpleNamespace(get_pixmap=lambda dpi: Pixmap())

    questions = [_question(id=qid, has_image=True, page_idx=1) for qid in ("Q4_4", "Q5_5")]
    key = "exam.pdf__12345678"
    image_dir = tmp_path / ".cache" / "exam_gpt" / "images" / key
    p._render_final_question_images(questions, Doc(), image_dir, key)

    assert [p.Path(q.image_path).name for q in questions] == [
        f"{key}_Q4_4_p2.png", f"{key}_Q5_5_p2.png",
    ]
    assert all((tmp_path / q.image_path).read_bytes() == b"same-page" for q in questions)
    assert all(not q.image_error for q in questions)


def test_final_image_generation_failure_sets_error_and_null_path(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(p.common, "ROOT_DIR", tmp_path)
    q = _question(has_image=True, page_idx=9)

    class Doc:
        def __len__(self):
            return 2

    p._render_final_question_images([q], Doc(), tmp_path / "images", "exam__hash")

    assert q.image_path is None and q.image_error
    assert "[ERROR]" in capsys.readouterr().out


def test_has_image_false_retains_old_image_and_clears_path(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(p.common, "ROOT_DIR", tmp_path)
    stale = tmp_path / ".cache" / "old.png"
    stale.parent.mkdir(parents=True)
    stale.write_bytes(b"keep")
    q = _question(has_image=False, image_path=stale.relative_to(tmp_path).as_posix())

    p._render_final_question_images([q], None, tmp_path / "images", "exam__hash")

    assert q.image_path is None and not q.image_error
    assert stale.read_bytes() == b"keep"
    assert "không tự xoá" in capsys.readouterr().out


def test_manual_false_flag_keeps_old_image_but_persists_null_path(monkeypatch, tmp_path, capsys):
    import json

    monkeypatch.setattr(p.common, "ROOT_DIR", tmp_path)
    pdf = tmp_path / "exam.pdf"
    pdf.write_bytes(b"pdf")
    q = _question(has_image=True, page_idx=0)
    image = tmp_path / ".cache" / "exam_gpt" / "images" / "old.png"
    image.parent.mkdir(parents=True)
    image.write_bytes(b"cropped-or-original")
    q.image_path = image.relative_to(tmp_path).as_posix()
    manual_path = p._manual_cache_path(pdf)
    p._write_manual_file(manual_path, "fingerprint", [q], source_hash="hash")
    payload = json.loads(manual_path.read_text(encoding="utf-8"))
    payload["_internal"][q.id]["has_image"] = False
    manual_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    monkeypatch.setattr(p, "ensure_ocr", lambda *_: pytest.fail("reuse must skip OCR"))
    monkeypatch.setattr(p, "_pdf_digest", lambda *_: pytest.fail("reuse must skip hashing"))

    result = p.preprocess_pdf(pdf, manual_review=False)

    saved = json.loads(manual_path.read_text(encoding="utf-8"))
    assert result[0].image_path is None and not result[0].has_image
    assert image.read_bytes() == b"cropped-or-original"
    assert saved["_internal"][q.id]["image_path"] is None
    assert "không tự xoá" in capsys.readouterr().out
