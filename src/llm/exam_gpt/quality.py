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
"""

from __future__ import annotations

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
