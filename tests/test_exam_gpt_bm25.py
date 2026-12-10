import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from src.llm.exam_gpt import bm25, books, cli, config, quality, retrieval
from src.llm.exam_gpt.preprocess import QuestionItem


@pytest.fixture
def context(monkeypatch, tmp_path):
    monkeypatch.setattr(books.common, "ROOT_DIR", tmp_path)
    path = tmp_path / "sách.md"
    path.write_text("# Tim\nTim bơm máu đi khắp cơ thể. Tăng huyết áp là bệnh mạn tính.\n",
                    encoding="utf-8")
    book = books.BookStore(path, books.common.file_sha256(path), "vs-test", "file-test", 500, 100)
    settings = replace(config.load_settings(), short_search_group=5, long_search_group=3,
                       file_search_results=5, file_search_results_short=3)
    return tmp_path, book, settings


def _question(number, *, qid=None):
    return QuestionItem(id=qid or f"Q{number}", q_num=str(number),
                        stem=f"Tăng huyết áp câu {number} ở đâu?",
                        options=["A. Tâm thất trái", "B. Tâm thất phải"])


def _response(chunks, *, start=0, file_id="file-test", filename="sách.md"):
    return SimpleNamespace(data=[
        SimpleNamespace(score=0.9 - index / 1000, file_id=file_id, filename=filename,
                        content=[SimpleNamespace(text=text)])
        for index, text in enumerate(chunks, start=start)])


def _chunks(count, *, start=0):
    return [f"Tăng huyết áp đoạn {start + index}" for index in range(count)]


def _client(calls, response):
    def search(store_id, **kwargs):
        calls.append((store_id, kwargs))
        return response(len(calls))
    return SimpleNamespace(vector_stores=SimpleNamespace(search=search))


def _cache_path(settings, book, items):
    slice_ = retrieval.plan_search_slices(items, settings)[0]
    return retrieval._slice_cache_path(slice_, settings, [book])


def _texts(result):
    return {question_id: [(passage.text, passage.book_path, passage.score)
                          for passage in passages]
            for question_id, passages in result.items()}


def test_tokenize_keeps_diacritics_and_builds_bigrams():
    tokens = bm25.tokenize("Tăng huyết áp là bệnh của người già 120/80")
    assert "tăng" in tokens and "huyết" in tokens
    assert "tăng huyết" in tokens
    assert "là" not in tokens and "của" not in tokens
    assert not any(" là " in token or " của " in token for token in tokens)
    assert "120" in tokens


def test_fold_matches_unaccented_query():
    assert bm25.fold("Tăng huyết áp, đái tháo đường") == "tang huyet ap, dai thao duong"
    assert set(bm25.tokenize(bm25.fold("Tăng huyết áp"), bigrams=False)) == \
        set(bm25.tokenize("tang huyet ap", bigrams=False))


def test_bm25_ranks_rare_term_above_common_term():
    index = bm25.Bm25Index.from_documents([
        bm25.tokenize("bệnh nhân bệnh nhân áp lực ổn định"),
        bm25.tokenize("tăng huyết áp nặng"),
    ])
    query = bm25.tokenize("huyết áp")
    rare = index.score(query, bm25.tokenize("tăng huyết áp nặng"))
    common = index.score(query, bm25.tokenize("bệnh nhân bệnh nhân áp lực ổn định"))
    assert rare > common > 0


def test_cached_slice_without_bm25_is_upgraded_without_api(context):
    root, book, settings = context
    calls = []
    items = [(_question(1), 4, "short")]
    retrieval.search_grouped_questions(_client(calls, lambda _: _response(_chunks(20))),
                                       items, [book], settings)
    path = _cache_path(settings, book, items)
    data = json.loads(path.read_text(encoding="utf-8"))
    old_entries = data["entries"]
    data.pop("bm25")
    old_keys = set(data)
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    def boom(*args, **kwargs):
        raise AssertionError("client không được gọi khi cache hit")

    exploding = SimpleNamespace(vector_stores=SimpleNamespace(search=boom))
    result = retrieval.search_grouped_questions(exploding, items, [book], settings)
    assert len(result["Q1"]) == 3 and len(calls) == 1
    upgraded = json.loads(path.read_text(encoding="utf-8"))
    assert set(upgraded) - old_keys == {"bm25"}
    assert upgraded["entries"] == old_entries
    assert upgraded["bm25"]["idf_source"] == "books"


def test_second_run_reuses_bm25_without_rewriting(context, monkeypatch):
    root, book, settings = context
    calls = []
    items = [(_question(1), 4, "short"), (_question(2), 4, "short")]
    retrieval.search_grouped_questions(_client(calls, lambda _: _response(_chunks(20))),
                                       items, [book], settings)
    writes = []
    monkeypatch.setattr(retrieval, "write_json",
                        lambda path, data, **kwargs: writes.append(path))
    metrics = {}
    retrieval.search_grouped_questions(_client(calls, lambda _: _response(_chunks(20))),
                                       items, [book], settings, metrics=metrics)
    assert writes == [] and len(calls) == 1
    assert metrics["bm25_cache_hits"] == 1
    assert metrics.get("bm25_scored_slices", 0) == 0


def test_entries_digest_mismatch_recomputes_bm25(context, monkeypatch):
    root, book, settings = context
    calls = []
    items = [(_question(1), 4, "short")]
    retrieval.search_grouped_questions(_client(calls, lambda _: _response(_chunks(20))),
                                       items, [book], settings)
    path = _cache_path(settings, book, items)
    data = json.loads(path.read_text(encoding="utf-8"))
    old_digest = data["bm25"]["entries_digest"]
    data["entries"][0]["text"] += " thêm chữ"
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    written = []

    def capture(path_, payload, **kwargs):
        written.append(payload)

    monkeypatch.setattr(retrieval, "write_json", capture)
    retrieval.search_grouped_questions(_client(calls, lambda _: _response(_chunks(20))),
                                       items, [book], settings)
    assert len(written) == 1 and len(calls) == 1
    expected = retrieval._entries_digest([entry["text"] for entry in data["entries"]])
    assert written[0]["bm25"]["entries_digest"] == expected != old_digest


def test_scores_align_by_position_for_same_content_different_ids(context):
    root, book, settings = context
    calls = []
    first = [(_question(1, qid="Q1"), 4, "short"), (_question(2, qid="Q2"), 4, "short")]
    retrieval.search_grouped_questions(_client(calls, lambda _: _response(_chunks(20))),
                                       first, [book], settings)
    path = _cache_path(settings, book, first)
    block = json.loads(path.read_text(encoding="utf-8"))["bm25"]
    assert len(block["variants"]["full"]["scores"]) == 2

    second = [(_question(1, qid="Q7"), 4, "short"), (_question(2, qid="Q8"), 4, "short")]
    metrics = {}
    retrieval.search_grouped_questions(_client(calls, lambda _: _response(_chunks(20))),
                                       second, [book], settings, metrics=metrics)
    assert len(calls) == 1 and metrics["bm25_cache_hits"] == 1
    assert len(list(path.parent.glob("*.json"))) == 1
    assert json.loads(path.read_text(encoding="utf-8"))["bm25"] == block


def test_bm25_failure_keeps_search_results(context, monkeypatch, tmp_path):
    root, book, settings = context
    items = [(_question(1), 4, "short"), (_question(2), 4, "short")]
    calls = []
    client = _client(calls, lambda _: _response(_chunks(20)))
    baseline = retrieval.search_grouped_questions(client, items, [book], settings)

    other_root = tmp_path / "chạy lại"
    other_root.mkdir()
    monkeypatch.setattr(books.common, "ROOT_DIR", other_root)

    def boom(*args, **kwargs):
        raise RuntimeError("BM25 hỏng")

    monkeypatch.setattr(retrieval, "_bm25_block", boom)
    broken = retrieval.search_grouped_questions(client, items, [book], settings)
    assert _texts(broken) == _texts(baseline)
    diagnostics = "".join(path.read_text(encoding="utf-8")
                          for path in (other_root / "logs" / "diagnostics").glob("*.jsonl"))
    assert "bm25_failed" in diagnostics
    cache_files = list((other_root / ".cache" / "exam_gpt" / "search_pool").glob("*.json"))
    assert cache_files
    assert all("bm25" not in json.loads(path.read_text(encoding="utf-8"))
               for path in cache_files)


def test_results_match_with_and_without_bm25_on_miss_and_hit(context, monkeypatch, tmp_path):
    root, book, settings = context
    items = [(_question(1), 4, "short"), (_question(2), 4, "short")]
    calls = []
    client = _client(calls, lambda _: _response(_chunks(20)))

    plain_root = tmp_path / "không bm25"
    plain_root.mkdir()
    monkeypatch.setattr(books.common, "ROOT_DIR", plain_root)
    plain = retrieval.search_grouped_questions(client, items, [book], settings)
    with_bm25_root = tmp_path / "có bm25"
    with_bm25_root.mkdir()
    monkeypatch.setattr(books.common, "ROOT_DIR", with_bm25_root)
    miss = retrieval.search_grouped_questions(client, items, [book], settings)
    hit = retrieval.search_grouped_questions(client, items, [book], settings)
    assert _texts(miss) == _texts(plain) == _texts(hit)
    assert _cache_path(settings, book, items).is_file()


def test_single_question_slice_gets_bm25(context):
    root, book, settings = context
    settings = replace(settings, short_search_group=1)
    items = [(_question(1), 4, "short")]
    retrieval.search_grouped_questions(_client([], lambda _: _response(_chunks(10))),
                                       items, [book], settings)
    block = json.loads(_cache_path(settings, book, items).read_text(encoding="utf-8"))["bm25"]
    assert len(block["variants"]["full"]["scores"]) == 1
    assert len(block["variants"]["full"]["scores"][0]) == 3
    assert len(block["variants"]["stem"]["scores"][0]) == 3
    assert block["entries_digest"]


def test_slice_with_hard_filter_and_soft_warning(context):
    root, book, settings = context
    chunks = ["Viêm phổi là nhiễm trùng nhu mô phổi, sốt và ho.",
              "TÀI LIỆU THAM KHẢO\n1. A (2020). Sách.\n2. B et al. Bài.",
              "Nhiễm trùng phổi (2020).\nSốt và ho et al."]
    items = [(_question(1), 4, "short")]
    result = retrieval.search_grouped_questions(_client([], lambda _: _response(chunks)),
                                                items, [book], settings)
    assert len(result["Q1"]) == 2  # bỏ đoạn HARD_FILTER
    data = json.loads(_cache_path(settings, book, items).read_text(encoding="utf-8"))
    filters = [entry["filter"] for entry in data["entries"]]
    assert retrieval.HARD_FILTER in filters and retrieval.SOFT_WARNING in filters
    assert len(data["bm25"]["variants"]["full"]["scores"][0]) == len(data["entries"])


def test_missing_book_falls_back_to_pool_idf(context):
    root, book, settings = context
    unique = root / "sách riêng.md"
    unique.write_text("# Riêng\nNội dung riêng cho kiểm thử IDF dự phòng về huyết áp.\n",
                      encoding="utf-8")
    book = books.BookStore(unique, books.common.file_sha256(unique), "vs-test", "file-test", 500, 100)
    unique.unlink()
    items = [(_question(1), 4, "short")]
    result = retrieval.search_grouped_questions(_client([], lambda _: _response(_chunks(20))),
                                                items, [book], settings)
    assert result["Q1"]
    block = json.loads(_cache_path(settings, book, items).read_text(encoding="utf-8"))["bm25"]
    assert block["idf_source"] == "pool"


def test_bm25_cache_report_and_cli_flag(context):
    root, book, settings = context
    folder = root / ".cache" / "exam_gpt" / "search_pool"
    folder.mkdir(parents=True)
    entries = [
        {"text": "tăng huyết áp", "score": 0.9, "book_path": "b.md", "book_sha256": "x",
         "filter": None, "reason": ""},
        {"text": "CÂU HỎI TỰ LƯỢNG GIÁ", "score": 0.8, "book_path": "b.md", "book_sha256": "x",
         "filter": retrieval.HARD_FILTER, "reason": "đề mục"},
        {"text": "suy tim", "score": 0.7, "book_path": "b.md", "book_sha256": "x",
         "filter": None, "reason": ""},
    ]
    scores = [[0.0, 0.0, 5.0]]
    payload = {"version": 1, "retrieval": retrieval.RETRIEVAL_VERSION, "kind": "short",
               "pool": 3, "questions": ["Q1"], "entries": entries,
               "bm25": {"version": bm25.BM25_VERSION, "tokenizer": bm25.TOKENIZER_VERSION,
                        "k1": bm25.K1, "b": bm25.B, "idf_source": "books",
                        "entries_digest": retrieval._entries_digest([e["text"] for e in entries]),
                        "variants": {name: {"scores": scores, "shared": [[0, 0, 0]]}
                                     for name in ("full", "stem", "fold")}}}
    (folder / "slice.json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    report = quality.bm25_cache_report()
    assert report["slices"] == 1 and report["questions"] == 1
    # top-1 BM25 là entries[2], hạng gốc 2 sau khi bỏ HARD_FILTER nên vẫn trong top-3
    assert report["top1_in_top3"] == 1.0
    assert report["top3_overlap2"] == 1.0
    assert report["zero_shared"] == 1.0
    assert report["rank_distribution"]["1-3"] == 1
    assert report["top1_agreement"]["full_stem"] == 1.0
    assert quality.bm25_cache_report(limit=0)["questions"] == 0
    assert cli.main(["--bm25-report"]) == 0


def test_book_indexes_builds_consistent_folded_idf(context):
    root, book, settings = context
    bm25._IDF_MEMO.clear()
    index, folded = bm25.book_indexes([book])
    assert folded.df["tang"] == index.df["tăng"]
    assert "tăng" not in folded.df

    path = next((root / ".cache" / "exam_gpt" / "bm25_idf").glob("*.json"))
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["fold"]["df"]["tang"] == folded.df["tang"]

    bm25._IDF_MEMO.clear()
    _, reloaded = bm25.book_indexes([book])
    assert reloaded.df == folded.df
