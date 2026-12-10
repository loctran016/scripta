"""Đo độ phủ của truy xuất theo nhóm so với truy xuất từng câu.

Công cụ này gọi OpenAI thật (vector store search) nên KHÔNG được dùng trong test
và không tự chạy khi kiểm thử. Cách dùng từ Python, sau khi đã có client, danh
sách câu hỏi và sách đã lập chỉ mục:

    from src.llm.exam_gpt.quality import group_recall_report
    group_recall_report(client, items, books, settings, force=False)

`items` là danh sách ``(QuestionItem, group_id, kind)``. Hàm in tỷ lệ các đoạn
top-k của truy xuất từng câu nằm trong pool của nhóm, tách riêng câu ngắn và
câu dài, rồi trả về cùng số liệu dưới dạng dict. Với mỗi câu, top-k là
``EXAM_GPT_FILE_SEARCH_RESULTS_SHORT`` (câu ngắn) hoặc
``EXAM_GPT_FILE_SEARCH_RESULTS``/``EXAM_GPT_RAG_TOP_K`` (câu dài).

``bm25_cache_report`` chỉ đọc cache trên đĩa (không gọi API), in tỷ lệ khớp
thứ hạng giữa BM25 và thứ hạng search gốc; chạy qua ``--bm25-report`` của CLI.
"""

from __future__ import annotations

import json
from typing import Any

from src.llm.exam_logging import log_print as print

from . import retrieval
from .books import BookStore
from .preprocess import QuestionItem
from .retrieval import Passage


def _text(passage: Passage) -> str:
    return retrieval._normalized(passage.text)


def compare_group_recall(per_question: dict[str, list[Passage]],
                         group_pools: dict[str, list[Passage]],
                         kinds: dict[str, str]) -> dict[str, dict[str, Any]]:
    """So sánh top-k từng câu với pool nhóm; trả thống kê tách short/long."""
    stats: dict[str, dict[str, Any]] = {
        kind: {"questions": 0, "passages": 0, "matched": 0, "full": 0,
               "containment": 0.0, "full_ratio": 0.0}
        for kind in ("short", "long")
    }
    for question_id, kind in kinds.items():
        bucket = stats.get(kind)
        if bucket is None:
            continue
        pool = {_text(passage) for passage in group_pools.get(question_id, [])}
        top = [_text(passage) for passage in per_question.get(question_id, [])]
        matched = sum(1 for text in top if text in pool)
        bucket["questions"] += 1
        bucket["passages"] += len(top)
        bucket["matched"] += matched
        if top and matched == len(top):
            bucket["full"] += 1
    for bucket in stats.values():
        bucket["containment"] = (bucket["matched"] / bucket["passages"]
                                 if bucket["passages"] else 0.0)
        bucket["full_ratio"] = (bucket["full"] / bucket["questions"]
                                if bucket["questions"] else 0.0)
    return stats


def group_recall_report(client: Any, items: list[tuple[QuestionItem, int, str]],
                        books: list[BookStore], settings: Any, *,
                        force: bool = False, file_key: str | None = None) -> dict[str, dict[str, Any]]:
    """Chạy cả hai cách truy xuất rồi in/trả tỷ lệ phủ của pool nhóm."""
    pools = retrieval.search_grouped_questions(
        client, items, books, settings, force=force, file_key=file_key,
        max_retries=settings.max_retries)
    per_question: dict[str, list[Passage]] = {}
    kinds: dict[str, str] = {}
    for question, _group_id, kind in items:
        kinds[question.id] = kind
        per_question[question.id] = retrieval.search_question(
            client, question, books, retrieval.per_question_results(settings, kind),
            force=force, file_key=file_key, max_retries=settings.max_retries)
    stats = compare_group_recall(per_question, pools, kinds)
    for kind, label in (("short", "câu ngắn"), ("long", "câu dài")):
        bucket = stats[kind]
        print(f"{label}: {bucket['questions']} câu | đoạn top-k nằm trong pool: "
              f"{bucket['matched']}/{bucket['passages']} ({bucket['containment']:.1%}) | "
              f"câu có đủ top-k trong pool: {bucket['full']}/{bucket['questions']} "
              f"({bucket['full_ratio']:.1%})")
    return stats


def _num(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _ratio(part: int, total: int) -> float:
    return part / total if total else 0.0


def _filtered_positions(entries: list[Any]) -> list[int]:
    """Vị trí entries giữ lại khi xếp hạng (bỏ đoạn HARD_FILTER)."""
    return [index for index, entry in enumerate(entries)
            if isinstance(entry, dict) and entry.get("filter") != retrieval.HARD_FILTER]


def _ranking(scores: list[Any], positions: list[int]) -> list[int]:
    return sorted(positions, key=lambda index: (-_num(scores[index]), index))


def bm25_cache_report(limit: int | None = None) -> dict[str, Any]:
    """Quét cache lát có khối bm25, so thứ hạng BM25 với thứ hạng search gốc (không gọi API)."""
    folder = retrieval._search_cache_dir()
    paths = sorted(folder.glob("*.json"))
    if limit is not None:
        paths = paths[:max(0, int(limit))]
    slices = questions = top1_in_top3 = top3_overlap2 = zero_shared = shared_questions = 0
    rank_buckets = {"1-3": 0, "4-6": 0, "7-10": 0, "11+": 0}
    agreement = {"full_stem": 0, "full_fold": 0, "stem_fold": 0}
    for path in paths:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            continue
        if not isinstance(data, dict):
            continue
        entries, block = data.get("entries"), data.get("bm25")
        variants = block.get("variants") if isinstance(block, dict) else None
        if not isinstance(entries, list) or not isinstance(variants, dict):
            continue
        full = variants.get("full") if isinstance(variants.get("full"), dict) else {}
        scores_rows = full.get("scores")
        if not isinstance(scores_rows, list) or not scores_rows:
            continue
        positions = _filtered_positions(entries)
        if not positions:
            continue
        slices += 1
        tops: dict[str, list[int | None]] = {"full": [], "stem": [], "fold": []}
        for question_index, scores in enumerate(scores_rows):
            if not isinstance(scores, list) or len(scores) != len(entries):
                continue
            questions += 1
            ranking = _ranking(scores, positions)
            original = positions.index(ranking[0])
            top1_in_top3 += original < 3
            top3_overlap2 += len(set(ranking[:3]) & set(positions[:3])) >= 2
            shared_rows = full.get("shared")
            shared_row = (shared_rows[question_index]
                          if isinstance(shared_rows, list) and question_index < len(shared_rows)
                          else None)
            if isinstance(shared_row, list):
                shared_questions += 1
                zero_shared += not any(shared_row)
            rank_buckets["1-3" if original < 3 else "4-6" if original < 6
                         else "7-10" if original < 10 else "11+"] += 1
            for name in tops:
                variant = variants.get(name)
                rows = variant.get("scores") if isinstance(variant, dict) else None
                row = (rows[question_index]
                       if isinstance(rows, list) and question_index < len(rows) else None)
                if isinstance(row, list) and len(row) == len(entries):
                    tops[name].append(_ranking(row, positions)[0])
                else:
                    tops[name].append(None)
        for left, right in (("full", "stem"), ("full", "fold"), ("stem", "fold")):
            agreement[f"{left}_{right}"] += sum(
                1 for one, two in zip(tops[left], tops[right])
                if one is not None and one == two)
    return {"slices": slices, "questions": questions,
            "top1_in_top3": _ratio(top1_in_top3, questions),
            "top3_overlap2": _ratio(top3_overlap2, questions),
            "zero_shared": _ratio(zero_shared, shared_questions),
            "rank_distribution": rank_buckets,
            "top1_agreement": {name: _ratio(value, questions)
                               for name, value in agreement.items()}}


def print_bm25_cache_report(limit: int | None = None) -> dict[str, Any]:
    """In báo cáo BM25 từ cache rồi trả về cùng số liệu (không gọi API)."""
    report = bm25_cache_report(limit)
    print(f"BM25: {report['slices']} lát, {report['questions']} câu (chỉ đọc cache)")
    print(f"- top-1 BM25 (full) nằm trong top-3 search gốc: {report['top1_in_top3']:.1%}")
    print(f"- top-3 BM25 trùng >= 2 đoạn với top-3 search gốc: {report['top3_overlap2']:.1%}")
    print(f"- câu không chia sẻ token nào với đoạn nào (zero_shared): {report['zero_shared']:.1%}")
    buckets = report["rank_distribution"]
    print("- vị trí gốc của đoạn BM25 top-1: "
          + ", ".join(f"{name}: {count}" for name, count in buckets.items()))
    labels = {"full_stem": "full/stem", "full_fold": "full/fold", "stem_fold": "stem/fold"}
    print("- top-1 trùng nhau: " + ", ".join(
        f"{labels[name]}: {report['top1_agreement'][name]:.1%}" for name in labels))
    return report
