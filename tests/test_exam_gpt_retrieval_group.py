import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from src.llm.exam_gpt import books, config, quality, retrieval, solve
from src.llm.exam_gpt.preprocess import QuestionItem


@pytest.fixture
def context(monkeypatch, tmp_path):
    monkeypatch.setattr(books.common, "ROOT_DIR", tmp_path)
    path = tmp_path / "sách.md"
    path.write_text("# Tim\nTim bơm máu đi khắp cơ thể.\n", encoding="utf-8")
    book = books.BookStore(path, books.common.file_sha256(path), "vs-test", "file-test", 500, 100)
    settings = replace(config.load_settings(), model="fake-model", short_search_group=5,
                       long_search_group=3, file_search_results=5, file_search_results_short=3)
    return tmp_path, book, settings


def _question(number, group=4):
    return QuestionItem(id=f"Q{number}", q_num=str(number), stem=f"Tim bơm máu câu {number} ở đâu?",
                        options=["A. Tâm thất trái", "B. Tâm thất phải"])


def _response(count, *, file_id="file-test", filename="sách.md", start=0):
    return SimpleNamespace(data=[
        SimpleNamespace(score=0.9 - index / 1000, file_id=file_id, filename=filename,
                        content=[SimpleNamespace(text=f"Đoạn {start + index}")])
        for index in range(count)])


def _client(calls, response):
    def search(store_id, **kwargs):
        calls.append((store_id, kwargs))
        return response(len(calls))
    return SimpleNamespace(vector_stores=SimpleNamespace(search=search))


def test_short_group_search_reduces_calls_and_caps_pool(context):
    _, book, settings = context
    calls = []
    client = _client(calls, lambda _: _response(60))
    items = [(_question(number), 4, "short") for number in range(49)]
    result = retrieval.search_grouped_questions(client, items, [book], settings)
    assert len(calls) == 10
    assert [kwargs["max_num_results"] for _store, kwargs in calls] == [15] * 9 + [12]
    assert len(result) == 49
    assert all(len(result[f"Q{number}"]) == 15 for number in range(45))
    assert all(len(result[f"Q{number}"]) == 12 for number in range(45, 49))


def test_group_size_one_restores_per_question_search(context):
    _, book, settings = context
    settings = replace(settings, short_search_group=1)
    calls = []
    client = _client(calls, lambda _: _response(20))
    items = [(_question(number), 4, "short") for number in range(10)]
    result = retrieval.search_grouped_questions(client, items, [book], settings)
    assert len(calls) == 10
    assert all(kwargs["max_num_results"] == 3 for _store, kwargs in calls)
    assert all(len(result[f"Q{number}"]) == 3 for number in range(10))


def test_long_group_uses_three_questions_and_long_top_k(context):
    _, book, settings = context
    calls = []
    client = _client(calls, lambda _: _response(30))
    items = [(_question(number), 7, "long") for number in range(7)]
    result = retrieval.search_grouped_questions(client, items, [book], settings)
    assert len(calls) == 3
    assert [kwargs["max_num_results"] for _store, kwargs in calls] == [15, 15, 5]
    assert len(result["Q0"]) == 15 and len(result["Q6"]) == 5


def test_plan_never_mixes_group_or_kind(context):
    _, _, settings = context
    items = [(_question(1), 4, "short"), (_question(2), 4, "short"),
             (_question(3), 4, "long"), (_question(4), 5, "short")]
    slices = retrieval.plan_search_slices(items, settings)
    assert [(item.group_id, item.kind, len(item.questions)) for item in slices] == [
        (4, "short", 2), (4, "long", 1), (5, "short", 1)]


def test_group_pool_is_the_only_allowed_source_for_each_question(context):
    _, book, settings = context
    calls = []
    client = _client(calls, lambda _: _response(20))
    items = [(_question(1), 4, "short"), (_question(2), 4, "short")]
    result = retrieval.search_grouped_questions(client, items, [book], settings)
    prepared = [solve.PreparedQuestion(question, group, kind, result[question.id])
                for question, group, kind in items]
    request = solve.make_requests(prepared, settings, "calc_only")[0]
    pool_ids = set(request.sources)
    assert pool_ids
    assert all(request.allowed[question.id] == pool_ids for question, _, _ in items)
    payload = json.loads(request.body["input"][1]["content"][0]["text"])
    assert all(set(row["source_ids"]) == pool_ids for row in payload["questions"])
    prompt = request.body["input"][0]["content"][0]["text"]
    assert "tối đa 3 nguồn" in prompt and "không dùng nguồn của câu khác" in prompt


def test_group_pool_does_not_leak_between_groups(
        context):
    _, book, settings = context

    def search(store_id, **kwargs):
        if "câu 1" in kwargs["query"]:
            return _response(5, start=100)
        return _response(5, start=200)

    client = SimpleNamespace(vector_stores=SimpleNamespace(search=search))
    items = [(_question(1), 4, "short"), (_question(2), 5, "short")]
    result = retrieval.search_grouped_questions(client, items, [book], settings)
    group4 = {passage.text for passage in result["Q1"]}
    group5 = {passage.text for passage in result["Q2"]}
    assert group4 and group5 and not group4 & group5


def test_cache_hit_skips_api_and_corrupt_cache_is_ignored(context):
    root, book, settings = context
    calls = []
    client = _client(calls, lambda _: _response(20))
    items = [(_question(1), 4, "short")]
    retrieval.search_grouped_questions(client, items, [book], settings)
    retrieval.search_grouped_questions(client, items, [book], settings)
    assert len(calls) == 1

    metrics = {"cache_hits": 0, "cache_misses": 0}
    retrieval.search_grouped_questions(client, items, [book], settings, metrics=metrics)
    assert len(calls) == 1 and metrics["cache_hits"] == 1

    cache_files = list((root / ".cache" / "exam_gpt" / "search_pool").glob("*.json"))
    assert cache_files
    for path in cache_files:
        path.write_text("{không hợp lệ", encoding="utf-8")
    retrieval.search_grouped_questions(client, items, [book], settings)
    assert len(calls) == 2


def test_cache_key_ignores_path_and_store_but_checks_book_content(context, tmp_path):
    root, book, settings = context
    calls = []
    client = _client(calls, lambda _: _response(20))
    items = [(_question(1), 4, "short")]
    retrieval.search_grouped_questions(client, items, [book], settings)
    cached = json.loads(next((root / ".cache" / "exam_gpt" / "search_pool").glob("*.json"))
                        .read_text(encoding="utf-8"))["entries"]
    assert cached and all(entry["book_sha256"] == book.sha256 for entry in cached)
    assert all(entry["book_path"] == str(book.path) for entry in cached)

    moved = tmp_path / "thư mục mới" / "sách.md"
    moved.parent.mkdir()
    moved.write_bytes(book.path.read_bytes())
    book.path.unlink()
    moved_book = books.BookStore(moved, book.sha256, "vs-recreated", "file-new", 500, 100)
    result = retrieval.search_grouped_questions(client, items, [moved_book], settings)
    assert len(calls) == 1
    assert result["Q1"][0].book_path == str(moved)

    moved.write_text("# Tim\nNội dung đã đổi.\n", encoding="utf-8")
    changed = books.BookStore(moved, books.common.file_sha256(moved), "vs-recreated", "file-new", 500, 100)
    retrieval.search_grouped_questions(client, items, [changed], settings)
    assert len(calls) == 2


def test_identical_slices_are_searched_once_per_run(context):
    _, book, settings = context
    settings = replace(settings, short_search_group=1)
    calls = []
    client = _client(calls, lambda _: _response(5))
    items = [(_question(1), 4, "short"), (_question(1), 5, "short")]
    items[1] = (items[1][0], 5, "short")
    metrics: dict = {}
    retrieval.search_grouped_questions(client, items, [book], settings, metrics=metrics)
    assert len(calls) == 1
    assert metrics["deduped_queries"] == 1


def test_failed_group_falls_back_to_single_question(context):
    _, book, settings = context
    settings = replace(settings, short_search_group=3)
    calls = []

    def search(store_id, **kwargs):
        calls.append(kwargs)
        if " || " in kwargs["query"]:
            return _response(1, start=0)
        return _response(2, start=len(calls))

    client = SimpleNamespace(vector_stores=SimpleNamespace(search=search))
    items = [(_question(number), 4, "short") for number in range(3)]
    metrics: dict = {}
    result = retrieval.search_grouped_questions(client, items, [book], settings, metrics=metrics)
    assert len(calls) == 4
    assert metrics["fallback_to_single"] == 1
    assert all(len(result[f"Q{number}"]) == 2 for number in range(3))


def test_api_call_count_is_sum_of_group_ceils(context):
    _, book, settings = context
    settings = replace(settings, short_search_group=2, long_search_group=2)
    calls = []
    client = _client(calls, lambda _: _response(20))
    items = ([(_question(number), 4, "short") for number in range(3)]
             + [(_question(10 + number), 5, "short") for number in range(2)]
             + [(_question(20 + number), 7, "long") for number in range(4)])
    result = retrieval.search_grouped_questions(client, items, [book], settings)
    assert len(calls) == 2 + 1 + 2
    assert len(result) == 9


def test_compare_group_recall_splits_short_and_long():
    pools = {"Q1": [retrieval.Passage("A", "sách", 1), retrieval.Passage("B", "sách", 1)],
             "Q2": [retrieval.Passage("C", "sách", 1)]}
    per_question = {"Q1": [retrieval.Passage("A", "sách", 1), retrieval.Passage("X", "sách", 1)],
                    "Q2": [retrieval.Passage("C", "sách", 1)]}
    stats = quality.compare_group_recall(per_question, pools, {"Q1": "short", "Q2": "long"})
    assert stats["short"]["matched"] == 1 and stats["short"]["passages"] == 2
    assert stats["short"]["containment"] == 0.5
    assert stats["short"]["full_ratio"] == 0.0
    assert stats["long"]["containment"] == 1.0 and stats["long"]["full_ratio"] == 1.0


def test_shared_store_maps_results_to_original_book_by_file_id(context):
    root, book, settings = context
    second_path = root / "sách 2.md"
    second_path.write_text("Nội dung sách hai", encoding="utf-8")
    second = books.BookStore(second_path, books.common.file_sha256(second_path), "vs-test", "file-2", 500, 100)
    calls = []
    client = _client(calls, lambda _: _response(5, file_id="file-2", filename="sách 2.md"))
    items = [(_question(1), 4, "short")]
    result = retrieval.search_grouped_questions(client, items, [book, second], settings)
    assert len(calls) == 1
    assert {passage.book_path for passage in result["Q1"]} == {str(second_path)}


def test_pool_never_exceeds_hard_cap_of_fifty(context):
    _, book, settings = context
    settings = replace(settings, short_search_group=20, file_search_results_short=3)
    calls = []
    client = _client(calls, lambda _: _response(80))
    items = [(_question(number), 4, "short") for number in range(20)]
    result = retrieval.search_grouped_questions(client, items, [book], settings)
    assert len(calls) == 1
    assert calls[0][1]["max_num_results"] == retrieval.MAX_SEARCH_RESULTS == 50
    assert len(result["Q0"]) == 50


@pytest.mark.parametrize(("top_k", "expected"), [(5, 10), (30, 50), (100, 50)])
def test_single_question_search_clamps_result_count(monkeypatch, context, top_k, expected):
    _, book, _ = context
    calls, diagnostics = [], []
    monkeypatch.setattr(retrieval, "log_diagnostic",
                        lambda *args, **kwargs: diagnostics.append(kwargs))
    client = SimpleNamespace(vector_stores=SimpleNamespace(
        search=lambda store_id, **kwargs: calls.append(kwargs) or _response(1)))
    metrics = {}

    retrieval.search_question(client, _question(1), [book], top_k, force=True, metrics=metrics)

    assert calls[0]["max_num_results"] == expected <= retrieval.MAX_SEARCH_RESULTS
    assert len([row for row in diagnostics if row.get("event") == "search_result_limit"]) == int(top_k > 25)


@pytest.mark.parametrize(("top_k", "expected"), [(5, 10), (30, 50), (100, 50)])
def test_group_fallback_clamps_result_count_and_logs_once(
        monkeypatch, context, top_k, expected):
    _, book, settings = context
    settings = replace(settings, long_search_group=2, file_search_results=top_k)
    calls, diagnostics = [], []

    def search(store_id, **kwargs):
        calls.append(kwargs)
        return _response(1)

    monkeypatch.setattr(retrieval, "log_diagnostic",
                        lambda *args, **kwargs: diagnostics.append(kwargs))
    client = SimpleNamespace(vector_stores=SimpleNamespace(search=search))
    metrics = {}
    items = [(_question(1), 7, "long"), (_question(2), 7, "long")]

    retrieval.search_grouped_questions(client, items, [book], settings, metrics=metrics)

    assert len(calls) == 3
    assert all(call["max_num_results"] == expected <= retrieval.MAX_SEARCH_RESULTS for call in calls)
    assert len([row for row in diagnostics if row.get("event") == "search_result_limit"]) == int(top_k > 25)


def test_cached_entry_resolves_moved_book_by_sha_in_known_dir(context):
    root, book, _ = context
    target = root / "workspace" / "de_thi" / "mới" / "sách.md"
    target.parent.mkdir(parents=True)
    target.write_bytes(book.path.read_bytes())
    entry = {"text": "Đoạn đã lưu", "book_path": str(root / "đường dẫn cũ.md"),
             "book_sha256": book.sha256, "score": 0.8, "filter": None, "reason": ""}
    passages = retrieval._entries_to_passages([entry], [], (), "exam")
    assert passages[0].book_path == str(target)

    unknown = dict(entry, book_sha256="không-có-sách", book_path=str(root / "mất.md"))
    passages = retrieval._entries_to_passages([unknown], [], (), "exam")
    assert passages[0].text == "Đoạn đã lưu"
