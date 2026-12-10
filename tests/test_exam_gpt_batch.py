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
    assert result.results["Q1"]["answer"] == result.results["Q2"]["answer"] == "A"
    assert result.candidates == []
    assert batch.pending_ids(path) == set()


def test_timeout_says_not_done_and_resume_says_found(monkeypatch, tmp_path, capsys):
    store, settings, requests = _setup(monkeypatch, tmp_path)

    class Files:
        def create(self, **kwargs):
            return SimpleNamespace(id="input-file")

    class Batches:
        def create(self, **kwargs):
            return SimpleNamespace(id="batch-1", status="validating")

        def retrieve(self, batch_id):
            return SimpleNamespace(status="in_progress", output_file_id=None, error_file_id=None)

    client = SimpleNamespace(files=Files(), batches=Batches())
    path = tmp_path / ".cache" / "exam_gpt" / "exam" / "hash" / "batch_state.json"
    assert batch.run_batch(client, requests, settings, "calc_only", [store], path, "exam",
                           max_wait_seconds=0) is None
    first = capsys.readouterr().out
    assert "Đã gửi batch batch-1" in first
    assert "CHƯA XONG" in first and "chưa xuất file" in first
    assert batch.run_batch(client, requests, settings, "calc_only", [store], path, "exam",
                           max_wait_seconds=0) is None
    second = capsys.readouterr().out
    assert "Đã tìm thấy batch batch-1" in second and "không gửi lại" in second


@pytest.mark.parametrize("value", ["-1", "0", "not-a-number", "inf", "1e999"])
def test_invalid_batch_wait_uses_default(monkeypatch, value):
    monkeypatch.setenv("EXAM_GPT_BATCH_WAIT", value)
    assert batch._wait_seconds() == 600.0


def test_expired_batch_returns_candidates_without_auto_sync(monkeypatch, tmp_path):
    store, settings, requests = _setup(monkeypatch, tmp_path)
    lines = batch._make_lines("exam", requests)
    output = json.dumps(_row(lines[0]["custom_id"], requests[0]), ensure_ascii=False)
    error = json.dumps({"custom_id": lines[1]["custom_id"], "error": "expired"})
    sync_calls = []

    class Files:
        def content(self, file_id):
            return SimpleNamespace(text=output if file_id == "output" else error)

    class Batches:
        def retrieve(self, batch_id):
            return SimpleNamespace(status="expired", output_file_id="output", error_file_id="errors")

    client = SimpleNamespace(files=Files(), batches=Batches(),
                             responses=SimpleNamespace(create=lambda **kwargs: sync_calls.append(1)))
    path, _ = _seed(monkeypatch, tmp_path, requests, lines)
    result = batch.run_batch(client, requests, settings, "calc_only", [store], path, "exam", max_wait_seconds=0)
    assert set(result.results) == {"Q1"}
    assert [(c.question_id, c.code, c.retry) for c in result.candidates] == [
        ("Q2", "BATCH_API_ERROR", batch.UNCERTAIN)]
    assert sync_calls == []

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


def _seed(monkeypatch, tmp_path, requests, lines):
    state = {"status": "in_progress", "batch_id": "batch-1", "fingerprint": batch._fingerprint(lines),
             "custom_ids": {line["custom_id"]: [item.question.id for item in request.questions]
                            for line, request in zip(lines, requests)}}
    path = tmp_path / "batch_state.json"
    path.write_text(json.dumps(state), encoding="utf-8")
    return path, state


def _client(output, error="", status="completed", responses=None):
    class Files:
        def content(self, file_id):
            return SimpleNamespace(text=output if file_id == "output" else error)

    class Batches:
        def retrieve(self, batch_id):
            return SimpleNamespace(status=status, output_file_id="output",
                                   error_file_id="errors" if error else None)

    return SimpleNamespace(files=Files(), batches=Batches(),
                           responses=responses or SimpleNamespace(create=lambda **kwargs: None))


def test_corrupted_jsonl_is_reported_without_silent_skip(monkeypatch, tmp_path):
    store, settings, requests = _setup(monkeypatch, tmp_path)
    lines = batch._make_lines("exam", requests)
    output = json.dumps(_row(lines[0]["custom_id"], requests[0]), ensure_ascii=False) + "\n{dòng hỏng"
    path, _ = _seed(monkeypatch, tmp_path, requests, lines)
    outcome = batch.run_batch(_client(output), requests, settings, "calc_only", [store], path, "exam",
                              max_wait_seconds=0)
    assert outcome.report["corrupted_lines"][0]["line"] == 2
    assert "dòng hỏng" in outcome.report["corrupted_lines"][0]["preview"]
    assert outcome.candidates[0].question_id == "Q2"
    assert outcome.candidates[0].code == "BATCH_OUTPUT_MISSING"


def test_non_200_is_not_recommended_and_usage_is_counted(monkeypatch, tmp_path):
    store, settings, requests = _setup(monkeypatch, tmp_path)
    lines = batch._make_lines("exam", requests)
    row = _row(lines[0]["custom_id"], requests[0])
    row["response"] = {"status_code": 500, "body": {"usage": {"input_tokens": 7, "output_tokens": 5}}}
    path, _ = _seed(monkeypatch, tmp_path, requests, lines)
    metrics = {"input_tokens": 0, "output_tokens": 0}
    outcome = batch.run_batch(_client(json.dumps(row)), requests, settings, "calc_only", [store], path,
                              "exam", max_wait_seconds=0, metrics=metrics)
    candidate = next(c for c in outcome.candidates if c.question_id == "Q1")
    assert candidate.code == "BATCH_OUTPUT_NON_200"
    assert candidate.retry == batch.RECOMMENDED
    assert metrics["input_tokens"] == 7 and metrics["output_tokens"] == 5


def test_non_200_insufficient_quota_is_not_recommended(monkeypatch, tmp_path):
    store, settings, requests = _setup(monkeypatch, tmp_path)
    lines = batch._make_lines("exam", requests)
    row = _row(lines[0]["custom_id"], requests[0])
    row["response"] = {"status_code": 429,
                       "body": {"error": {"code": "insufficient_quota", "message": "quota"}}}
    path, _ = _seed(monkeypatch, tmp_path, requests, lines)
    outcome = batch.run_batch(_client(json.dumps(row)), requests, settings, "calc_only", [store], path,
                              "exam", max_wait_seconds=0)
    candidate = next(c for c in outcome.candidates if c.question_id == "Q1")
    assert candidate.retry == batch.NOT_RECOMMENDED


@pytest.mark.parametrize("response", [None, [], "bad"])
def test_malformed_response_shape_is_request_error_and_keeps_other_output(monkeypatch, tmp_path, response):
    store, settings, requests = _setup(monkeypatch, tmp_path)
    lines = batch._make_lines("exam", requests)
    good = _row(lines[1]["custom_id"], requests[1])
    bad = {"custom_id": lines[0]["custom_id"], "response": response}
    path, _ = _seed(monkeypatch, tmp_path, requests, lines)
    outcome = batch.run_batch(_client("\n".join([json.dumps(bad), json.dumps(good)])),
                              requests, settings, "calc_only", [store], path,
                              "exam", max_wait_seconds=0)
    assert set(outcome.results) == {"Q2"}
    assert [(c.question_id, c.code) for c in outcome.candidates] == [
        ("Q1", "BATCH_RESPONSE_INVALID")]


def test_duplicate_custom_id_across_output_and_error_is_not_selected(monkeypatch, tmp_path):
    store, settings, requests = _setup(monkeypatch, tmp_path)
    lines = batch._make_lines("exam", requests)
    output = json.dumps(_row(lines[0]["custom_id"], requests[0]), ensure_ascii=False)
    error = json.dumps({"custom_id": lines[0]["custom_id"],
                        "error": {"code": "server_error", "message": "failed"}})
    path, _ = _seed(monkeypatch, tmp_path, requests, lines)
    outcome = batch.run_batch(_client(output, error=error), requests, settings, "calc_only", [store], path,
                              "exam", max_wait_seconds=0)
    candidate = next(c for c in outcome.candidates if c.question_id == "Q1")
    assert candidate.code == "BATCH_DUPLICATE_CUSTOM_ID"
    assert "Q1" not in outcome.results


@pytest.mark.parametrize(
    "options,code,retry",
    [(["A. aspirin"], "QUESTION_INPUT_INCOMPLETE", batch.NOT_RECOMMENDED),
     (["A. aspirin", "B. insulin", "C. heparin", "D. saline"], "FIELD_ANSWER_NULL", batch.UNCERTAIN)],
)
def test_error_answer_null_is_sync_candidate_and_not_pass_or_cached(
        monkeypatch, tmp_path, options, code, retry):
    store, settings, requests = _setup(monkeypatch, tmp_path)
    requests = requests[:1]
    requests[0].questions[0].question.options = options
    lines = batch._make_lines("exam", requests)
    row = _row(lines[0]["custom_id"], requests[0])
    body = row["response"]["body"]
    data = json.loads(body["output_text"])
    data["results"][0]["answer"] = None
    body["output_text"] = json.dumps(data, ensure_ascii=False)
    path, _ = _seed(monkeypatch, tmp_path, requests, lines)
    outcome = batch.run_batch(_client(json.dumps(row)), requests, settings, "calc_only", [store], path,
                              "exam", max_wait_seconds=0)
    assert outcome.results == {}
    assert outcome.candidates[0].code == code
    assert outcome.candidates[0].retry == retry
    assert outcome.report["pass_requests"] == 0
    assert outcome.report["error_questions"] == 1


def test_unhashable_unknown_custom_id_does_not_break_state_write(monkeypatch, tmp_path):
    store, settings, requests = _setup(monkeypatch, tmp_path)
    lines = batch._make_lines("exam", requests)
    bad = {"custom_id": lines[0]["custom_id"], "response": {"status_code": 200, "body": []}}
    unknown = {"custom_id": ["unhashable"], "response": {"status_code": 200, "body": []}}
    path, _ = _seed(monkeypatch, tmp_path, requests, lines)
    outcome = batch.run_batch(_client("\n".join([json.dumps(bad), json.dumps(unknown)])),
                              requests, settings, "calc_only", [store], path,
                              "exam", max_wait_seconds=0)
    assert outcome.candidates[0].code == "BATCH_RESPONSE_INVALID"


@pytest.mark.parametrize("status", [[429], {"code": 429}])
def test_retry_status_with_unhashable_value_is_uncertain(status):
    assert batch._retry_for_status(status) == batch.UNCERTAIN


def test_duplicate_and_unknown_custom_ids_are_reported(monkeypatch, tmp_path):
    store, settings, requests = _setup(monkeypatch, tmp_path)
    lines = batch._make_lines("exam", requests)
    valid = json.dumps(_row(lines[0]["custom_id"], requests[0]), ensure_ascii=False)
    ghost = json.dumps({"custom_id": "ghost", "response": {"status_code": 200, "body": {}}})
    output = "\n".join([valid, valid, ghost])
    path, _ = _seed(monkeypatch, tmp_path, requests, lines)
    outcome = batch.run_batch(_client(output), requests, settings, "calc_only", [store], path, "exam",
                              max_wait_seconds=0)
    duplicate = next(c for c in outcome.candidates if c.question_id == "Q1")
    assert duplicate.code == "BATCH_DUPLICATE_CUSTOM_ID"
    assert duplicate.retry == batch.UNCERTAIN
    assert outcome.report["unknown_custom_ids"] == ["ghost"]


def test_question_validation_error_keeps_other_questions(monkeypatch, tmp_path):
    store, settings, requests = _setup(monkeypatch, tmp_path)
    settings = replace(settings, short_per_request=2)
    items = []
    for request in requests:
        items.append(solve.PreparedQuestion(request.questions[0].question, 4, "short",
                                            [retrieval.Passage("Tim bơm máu đi khắp cơ thể.",
                                                               str(store.path), 0.9)]))
    grouped = solve.make_requests(items, settings, "calc_only")
    assert len(grouped) == 1
    lines = batch._make_lines("exam", grouped)
    results = []
    for index, item in enumerate(grouped[0].questions):
        results.append({"id": item.question.id, "answer": "Z" if index == 0 else "A",
                        "explanation": "Giải thích", "hint": "Gợi ý", "formula_work": None,
                        "source_ids": sorted(grouped[0].allowed[item.question.id]),
                        "quote": "Tim bơm máu đi khắp cơ thể.", "grounded": True})
    row = {"custom_id": lines[0]["custom_id"],
           "response": {"status_code": 200, "body": {"status": "completed",
                       "output_text": json.dumps({"results": results}, ensure_ascii=False)}}}
    path, _ = _seed(monkeypatch, tmp_path, grouped, lines)
    outcome = batch.run_batch(_client(json.dumps(row)), grouped, settings, "calc_only", [store], path,
                              "exam", max_wait_seconds=0)
    assert set(outcome.results) == {"Q2"}
    assert [(c.question_id, c.code) for c in outcome.candidates] == [
        ("Q1", "BATCH_QUESTION_VALIDATION_ERROR")]


def test_finished_unresolved_stale_state_requires_rebatch(monkeypatch, tmp_path):
    store, settings, requests = _setup(monkeypatch, tmp_path)
    lines = batch._make_lines("exam", requests)
    path = tmp_path / "batch_state.json"
    path.write_text(json.dumps({"status": "finished_unresolved", "batch_id": "batch-1",
                                "fingerprint": "old-fingerprint",
                                "custom_ids": {line["custom_id"]: [item.question.id for item in request.questions]
                                               for line, request in zip(lines, requests)},
                                "candidates": [{"question_id": "Q2", "code": "BATCH_OUTPUT_MISSING",
                                                "retry": "RECOMMENDED", "detail": "thiếu"}],
                                "report": {"requests": 2}}), encoding="utf-8")

    class Forbidden:
        def __getattr__(self, name):
            raise AssertionError("không được gọi API khi chưa --rebatch")

    client = SimpleNamespace(files=Forbidden(), batches=Forbidden(), responses=Forbidden())
    diagnostics = []
    monkeypatch.setattr(batch, "log_diagnostic",
                        lambda *args, **kwargs: diagnostics.append((args, kwargs)))
    with pytest.raises(ValueError, match="Nội dung câu hỏi đã khác batch trước"):
        batch.run_batch(client, requests, settings, "calc_only", [store], path, "exam",
                        max_wait_seconds=0)
    assert diagnostics[0][1]["code"] == "BATCH_STATE_STALE"
    assert diagnostics[0][1]["changed_question_count"] == 2


def test_finished_state_with_different_questions_requires_rebatch(monkeypatch, tmp_path):
    store, settings, requests = _setup(monkeypatch, tmp_path)
    lines = batch._make_lines("exam", requests)
    path = tmp_path / "batch_state.json"
    path.write_text(json.dumps({"status": "finished", "batch_id": "batch-1",
                                "fingerprint": "old-fingerprint",
                                "custom_ids": {line["custom_id"]: [item.question.id for item in request.questions]
                                               for line, request in zip(lines, requests)}}), encoding="utf-8")

    class Forbidden:
        def __getattr__(self, name):
            raise AssertionError("không được gửi batch mới khi chưa --rebatch")

    client = SimpleNamespace(files=Forbidden(), batches=Forbidden(), responses=Forbidden())
    with pytest.raises(ValueError, match="--rebatch"):
        batch.run_batch(client, requests, settings, "calc_only", [store], path, "exam",
                        max_wait_seconds=0)


def test_finished_unresolved_matching_fingerprint_returns_old_candidates(monkeypatch, tmp_path):
    store, settings, requests = _setup(monkeypatch, tmp_path)
    lines = batch._make_lines("exam", requests)
    path = tmp_path / "batch_state.json"
    path.write_text(json.dumps({"status": "finished_unresolved", "batch_id": "batch-1",
                                "fingerprint": batch._fingerprint(lines),
                                "custom_ids": {line["custom_id"]: [item.question.id for item in request.questions]
                                               for line, request in zip(lines, requests)},
                                "candidates": [{"question_id": "Q2", "code": "BATCH_OUTPUT_MISSING",
                                                "retry": "RECOMMENDED", "detail": "thiếu"}],
                                "report": {"requests": 2}}), encoding="utf-8")

    class Forbidden:
        def __getattr__(self, name):
            raise AssertionError("không được gọi API khi chưa --rebatch")

    client = SimpleNamespace(files=Forbidden(), batches=Forbidden(), responses=Forbidden())
    outcome = batch.run_batch(client, requests, settings, "calc_only", [store], path, "exam",
                              max_wait_seconds=0)
    assert outcome.results == {}
    assert [c.question_id for c in outcome.candidates] == ["Q2"]
    assert outcome.report["requests"] == 2


def test_batch_status_and_content_retry_temporary_errors(monkeypatch, tmp_path):
    store, settings, requests = _setup(monkeypatch, tmp_path)
    settings = replace(settings, max_retries=2)
    lines = batch._make_lines("exam", requests)
    output = "\n".join(json.dumps(_row(line["custom_id"], request), ensure_ascii=False)
                       for line, request in zip(lines, requests))
    path, _ = _seed(monkeypatch, tmp_path, requests, lines)
    monkeypatch.setattr(batch, "_retry_delay", lambda _: 0)
    monkeypatch.setattr(batch.time, "sleep", lambda _: None)
    metrics, diagnostics = {}, []
    monkeypatch.setattr(batch, "log_diagnostic",
                        lambda *args, **kwargs: diagnostics.append((args, kwargs)))

    class ServiceUnavailable(Exception):
        status_code = 503

    class Files:
        calls = 0

        def content(self, file_id):
            self.calls += 1
            if self.calls == 1:
                raise ServiceUnavailable("content temporarily unavailable")
            return SimpleNamespace(text=output)

    class Batches:
        calls = 0

        def retrieve(self, batch_id):
            self.calls += 1
            if self.calls == 1:
                raise ServiceUnavailable("retrieve temporarily unavailable")
            return SimpleNamespace(status="completed", output_file_id="output", error_file_id=None)

    files, batches = Files(), Batches()
    outcome = batch.run_batch(
        SimpleNamespace(files=files, batches=batches), requests, settings, "calc_only",
        [store], path, "exam", max_wait_seconds=0, metrics=metrics)
    assert set(outcome.results) == {"Q1", "Q2"}
    assert metrics["retries"] == 2
    assert [entry[1]["event"] for entry in diagnostics] == ["retry", "retry"]
    assert [entry[1]["attempt"] for entry in diagnostics] == [1, 1]


def test_cancel_batch_marks_state_and_unblocks_next_run(monkeypatch, tmp_path):
    monkeypatch.setattr(books.common, "ROOT_DIR", tmp_path)
    path = tmp_path / "batch_state.json"
    path.write_text(json.dumps({"status": "in_progress", "batch_id": "batch-1",
                                "fingerprint": "old",
                                "custom_ids": {"exam__g4__short__0": ["Q1"]}}), encoding="utf-8")
    cancelled = []

    class Batches:
        def cancel(self, batch_id):
            cancelled.append(batch_id)
            return SimpleNamespace(status="cancelling")

    client = SimpleNamespace(batches=Batches())
    assert batch.cancel_batch(client, path, "exam") == "cancelling"
    assert cancelled == ["batch-1"]
    assert json.loads(path.read_text(encoding="utf-8"))["status"] == "cancelled"
    assert batch.pending_ids(path) == set()
    assert batch.cancel_batch(client, path, "exam") == ""


def test_cancel_batch_without_saved_id_refuses(monkeypatch, tmp_path):
    monkeypatch.setattr(books.common, "ROOT_DIR", tmp_path)
    path = tmp_path / "batch_state.json"
    path.write_text(json.dumps({"status": "validating", "batch_id": None,
                                "custom_ids": {"exam__g4__short__0": ["Q1"]}}), encoding="utf-8")

    class Forbidden:
        def __getattr__(self, name):
            raise AssertionError("không được gọi API khi chưa có batch_id")

    with pytest.raises(ValueError, match="chưa lưu ID"):
        batch.cancel_batch(SimpleNamespace(batches=Forbidden()), path, "exam")


def test_cancel_batch_on_finished_batch_refuses_and_keeps_state(monkeypatch, tmp_path):
    monkeypatch.setattr(books.common, "ROOT_DIR", tmp_path)
    path = tmp_path / "batch_state.json"
    path.write_text(json.dumps({"status": "in_progress", "batch_id": "batch-1",
                                "custom_ids": {"exam__g4__short__0": ["Q1"]}}), encoding="utf-8")

    class Batches:
        def cancel(self, batch_id):
            return SimpleNamespace(status="completed")

    with pytest.raises(ValueError, match="đã kết thúc"):
        batch.cancel_batch(SimpleNamespace(batches=Batches()), path, "exam")
    assert json.loads(path.read_text(encoding="utf-8"))["status"] == "in_progress"


def test_state_settings_fills_missing_new_fields_from_fallback(monkeypatch, tmp_path):
    monkeypatch.setattr(books.common, "ROOT_DIR", tmp_path)
    settings = replace(config.load_settings(), short_search_group=9, long_search_group=7,
                       file_search_results_short=4)
    restored = batch._state_settings(
        {"context": {"settings": {"model": "fake-model"}}}, settings)
    assert restored.model == "fake-model"
    assert restored.short_search_group == 9
    assert restored.long_search_group == 7
    assert restored.file_search_results_short == 4


def test_legacy_sources_single_book_uses_that_book_without_api(monkeypatch, tmp_path):
    monkeypatch.setattr(books.common, "ROOT_DIR", tmp_path)
    first = tmp_path / "sách 1.md"
    second = tmp_path / "sách 2.md"
    first.write_text("Nội dung một", encoding="utf-8")
    second.write_text("Nội dung hai", encoding="utf-8")
    book = books.BookStore(first, "hash-1", "vs-1", "file-1", 500, 100)
    payload = {"sources": [{"id": "S1", "text": "Đoạn chưa có trong cache"}]}
    sources = batch._legacy_sources(payload, [book], "exam")
    assert sources["S1"].book_path == str(first)
    with pytest.raises(ValueError, match="không gọi lại search"):
        batch._legacy_sources(payload, [book, books.BookStore(second, "hash-2", "vs-2", "file-2", 500, 100)],
                              "exam")


def test_state_books_resolves_windows_path_by_sha(monkeypatch, tmp_path):
    monkeypatch.setattr(books.common, "ROOT_DIR", tmp_path)
    book_path = tmp_path / "workspace" / "de_thi" / "sách.md"
    book_path.parent.mkdir(parents=True)
    book_path.write_text("Nội dung sách", encoding="utf-8")
    digest = books.common.file_sha256(book_path)
    state = {"batch_id": "batch-1",
             "context": {"books": [digest], "settings": {}, "formula_mode": "calc_only"}}
    state_path = tmp_path / ".cache" / "exam_gpt" / "exam" / ("a" * 64) / "batch_state.json"
    state_path.parent.mkdir(parents=True)
    (state_path.parent.parent / "vectorstore.json").write_text(json.dumps({
        "book_path": r"C:\Users\cu\sách.md", "book_sha256": digest,
        "vector_store_id": "vs-1", "file_id": "file-1", "chunk": 500, "overlap": 100,
    }, ensure_ascii=False), encoding="utf-8")
    result = batch._state_books(state, state_path, config.load_settings())
    assert result[0].path == book_path.resolve()
    assert result[0].sha256 == digest


def test_legacy_sources_matches_normalized_retrieval_cache(monkeypatch, tmp_path):
    monkeypatch.setattr(books.common, "ROOT_DIR", tmp_path)
    first = tmp_path / "sách 1.md"
    second = tmp_path / "sách 2.md"
    first.write_text("Nội dung một", encoding="utf-8")
    second.write_text("Nội dung hai", encoding="utf-8")
    cache_dir = tmp_path / ".cache" / "exam_gpt" / "search"
    cache_dir.mkdir(parents=True)
    (cache_dir / "entry.json").write_text(json.dumps([{
        "text": "Dòng một\nDòng hai", "book_path": str(second), "score": 0.7,
    }], ensure_ascii=False), encoding="utf-8")
    payload = {"sources": [{"id": "S1", "text": "Dòng một\nDòng hai"}]}
    sources = batch._legacy_sources(
        payload, [books.BookStore(first, "hash-1", "vs-1", "file-1", 500, 100),
                  books.BookStore(second, "hash-2", "vs-2", "file-2", 500, 100)], "exam")
    assert sources["S1"].book_path == str(second)


@pytest.mark.parametrize("value", ["0", "-2", "abc"])
def test_invalid_search_group_setting_fails_clearly(monkeypatch, value):
    monkeypatch.setenv("EXAM_GPT_SHORT_SEARCH_GROUP", value)
    with pytest.raises(ValueError, match="EXAM_GPT_SHORT_SEARCH_GROUP"):
        config.load_settings()


def test_incomplete_batch_output_salvages_finished_questions(monkeypatch, tmp_path):
    store, settings, requests = _setup(monkeypatch, tmp_path)
    combined = solve.SolveRequest(
        requests[0].questions + requests[1].questions, requests[0].body,
        {**requests[0].sources, **requests[1].sources},
        {**requests[0].allowed, **requests[1].allowed})
    requests = [combined]
    lines = batch._make_lines("exam", requests)
    row = _row(lines[0]["custom_id"], requests[0])
    body = row["response"]["body"]
    data = json.loads(body["output_text"])
    full = json.dumps({"results": [data["results"][0],
                                    dict(data["results"][0], id="Q2")]}, ensure_ascii=False)
    body["output_text"] = full[:full.index('{"id": "Q2"')]
    body["status"] = "incomplete"
    path, _ = _seed(monkeypatch, tmp_path, requests, lines)
    outcome = batch.run_batch(_client(json.dumps(row)), requests, settings, "calc_only", [store], path,
                              "exam", max_wait_seconds=0)
    assert set(outcome.results) == {"Q1"}
    assert [(c.question_id, c.code, c.retry) for c in outcome.candidates] == [
        ("Q2", "BATCH_QUESTION_VALIDATION_ERROR", batch.RECOMMENDED)]
    assert outcome.report["request_errors"] == []
