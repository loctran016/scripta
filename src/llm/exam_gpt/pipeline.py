"""Điều phối đầu vào, chọn sách, truy xuất và giải đề."""

from __future__ import annotations

import json
import os
import re
import sys
import unicodedata
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any

import questionary
from openai import OpenAI, OpenAIError
from rich.panel import Panel
from rich.text import Text
from src.core import common, ui
from src.core.pdf_utils import open_pdf
from src.core.quality_check import slugify_vi
from src.llm.exam_logging import ExamFileLogger, activate_logger, log_prompt, restore_logger
from src.llm.exam_logging import log_print as print
from .batch import (_ACTIVE, NOT_RECOMMENDED, _read_state, book_display_names, cancel_batch,
                    _requests_from_state, _reviewed_questions, _saved_input_rows, _state_books,
                    _state_settings, pending_ids, resume_pending_batch, run_batch)
from .books import ensure_stores, save_pending_selection, save_selection, select_books
from .config import Settings
from .events import log_diagnostic, log_event, redact
from .export import _export_exam
from .preprocess import classify_question, ensure_ocr, preprocess_pdf
from .retrieval import search_grouped_questions
from .solve import (_labels, PreparedQuestion, error_result, load_result, make_requests,
                   solve_sync)
from .storage import write_json


def _scan_inputs(inputs: list[Path]) -> list[tuple[Path, Path]]:
    result = []
    seen: set[Path] = set()
    for source in inputs:
        if source.is_dir():
            candidates = []
            for directory, dirs, names in os.walk(source):
                dirs[:] = sorted(name for name in dirs if not name.startswith("."))
                candidates.extend(Path(directory) / name for name in sorted(names)
                                  if not name.startswith(".") and Path(name).suffix.lower() == ".pdf")
        elif source.is_file() and source.suffix.lower() == ".pdf" and not source.name.startswith("."):
            candidates = [source]
        else:
            candidates = []
        for path in candidates:
            if path not in seen:
                seen.add(path)
                result.append((path, path.parent if source.is_dir() else source))
    return result


def _subject(path: Path, explicit: str | None) -> tuple[str, str]:
    raw = unicodedata.normalize("NFC", (explicit or "").strip())
    if not raw:
        try:
            relative = path.resolve().relative_to(common.DE_THI_DIR.resolve())
            if len(relative.parts) > 1:
                raw = relative.parts[0]
        except ValueError:
            pass
    if not raw:
        with open_pdf(path) as doc:
            for line in doc[0].get_text("text").splitlines():
                value = unicodedata.normalize("NFC", re.sub(r"\s+", " ", line).strip())
                if len(value) >= 3 and not re.search(r"\b(?:đề|thi|câu|lưu hành|copyright)\b", value, re.I):
                    raw = value
                    break
    raw = raw or "Tổng hợp"
    slug = slugify_vi(raw) or "tong-hop"
    label = raw.replace("-", " ").title() if re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)+", raw) else raw
    return slug, label


def _previous(path: Path, questions: list, exam_id: str) -> tuple[set[str], dict[str, dict]]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        rows = {q["id"]: q for q in payload["questions"]}
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise ValueError("--retry-failed cần file đề JSON đã xuất trước đó.") from exc
    used: set[str] = set()
    failures: set[str] = set()
    preserved: dict[str, dict] = {}
    for q in questions:
        base = f"{exam_id}_Q{q.q_num}"
        unique, suffix = base, 1
        while unique in used:
            unique = f"{base}_{suffix}"
            suffix += 1
        used.add(unique)
        if unique not in rows:
            raise ValueError("Đề đã thay đổi số câu; không thể chỉ chạy lại câu lỗi.")
        if q.has_image or q.image_error or rows[unique].get("status") == "error":
            failures.add(q.id)
        else:
            preserved[unique] = rows[unique]
    if used != set(rows):
        raise ValueError("Đề đã thay đổi số câu; không thể chỉ chạy lại câu lỗi.")
    return failures, preserved


def _allows_slug_label(path: Path, explicit: str | None) -> bool:
    raw = (explicit or "").strip()
    if not raw:
        try:
            relative = path.resolve().relative_to(common.DE_THI_DIR.resolve())
            raw = relative.parts[0] if len(relative.parts) > 1 else ""
        except ValueError:
            return False
    return bool(re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)+", raw))


def _error(group: int, message: str) -> dict[str, Any]:
    return {"group_id": group, "answer": None, "status": "error", "hint": None,
            "formula_work": None, "explanation": message, "textbook_excerpt": None,
            "note_ref": "Không có trích dẫn từ sách"}


def _image_skip_result(q: Any, group: int) -> dict[str, Any]:
    if q.image_path:
        guidance = (
            "Câu này cần hình ảnh, chưa được giải tự động. Vui lòng giải tay hoặc nhờ AI "
            f"giải với tài liệu hình ảnh học đính kèm. Ảnh trang PDF chứa câu này: {q.image_path} "
            "(chứa cả trang — bạn tự crop vùng ảnh minh họa)."
        )
    else:
        guidance = (
            "Câu này cần hình ảnh, chưa được giải tự động. Không tạo được ảnh trang PDF; "
            "hãy kiểm tra PDF và page_idx trong manual_review.json."
        )
    return {"group_id": group, "answer": None, "status": "error", "hint": None,
            "formula_work": None, "explanation": None, "textbook_excerpt": None,
            "note_ref": "Câu có hình, chưa được giải tự động",
            "_huong_dan": guidance, "image_path": q.image_path}


def _print_image_skip_panel(questions: list, file_key: str) -> None:
    image_questions = [q for q in questions if q.has_image or q.image_error]
    if not image_questions:
        return
    text = Text(f"Đã bỏ qua {len(image_questions)} câu để bạn tự giải tay:\n\n")
    for q in image_questions:
        filename = Path(q.image_path).name if q.image_path else "KHÔNG TẠO ĐƯỢC ẢNH"
        line = f"  • {q.id:<7} (trang {q.page_idx + 1})  ảnh: {filename}"
        text.append(line + "\n", style="red" if q.image_error or not q.image_path else None)
    text.append(f"\nĐường dẫn đầy đủ: .cache/exam_gpt/images/{file_key}/\n")
    text.append("Kết quả giải đề đã ghi các câu này với answer=null.")
    ui.console.print(Panel(text, title="Câu có hình ảnh — KHÔNG giải tự động",
                           border_style="yellow"))


def _can_prompt_for_sync() -> bool:
    return bool(
        getattr(sys.stdin, "isatty", lambda: False)()
        and getattr(sys.stdout, "isatty", lambda: False)()
        and not os.getenv("CI")
    )


def _request_sync_consent(candidate_count: int, file_key: str) -> bool:
    if not _can_prompt_for_sync():
        return False
    log_prompt(f"Chạy Sync cho {candidate_count} câu chưa có kết quả hợp lệ? [y/N] ")
    try:
        answer = input().strip().casefold()
    except EOFError:
        answer = ""
    log_event(file_key, "batch", "skip", message=f"Sync: người dùng trả lời {answer!r}")
    return answer in {"y", "yes", "có", "co"}


def _format_batch_report(outcome: Any) -> str:
    report = outcome.report or {}
    requests_count = int(report.get("requests") or 0)
    passed = int(report.get("pass_requests") or 0)
    lines = ["", "EXAM GPT — BATCH DIAGNOSTIC REPORT",
             f"Batch ID: {report.get('batch_id') or '?'}   Batch status: {report.get('batch_status') or '?'}",
             f"Batch requests: {requests_count} | PASS: {passed} | lỗi/thiếu: {requests_count - passed}",
             f"Câu hỏi: PASS {report.get('pass_questions', 0)} | WARNING {report.get('warning_questions', 0)} | "
             f"ERROR {report.get('error_questions', 0)}"]
    for row in report.get("request_errors") or []:
        question_ids = row.get("question_ids") or []
        span = question_ids[0] if len(question_ids) == 1 else (
            f"{question_ids[0]}–{question_ids[-1]}" if question_ids else "?")
        lines.append(f"  {row.get('custom_id')} — {row.get('code')} ({row.get('retry')}) "
                     f"— {row.get('detail')} — {span}")
    corrupted = report.get("corrupted_lines") or []
    if corrupted:
        lines.append(f"Dòng JSONL hỏng: {len(corrupted)}")
    if report.get("unknown_custom_ids"):
        lines.append("custom_id lạ: " + ", ".join(report["unknown_custom_ids"]))
    runnable = [candidate for candidate in outcome.candidates if candidate.retry != NOT_RECOMMENDED]
    lines.append(f"Sync candidates: {len(runnable)} câu")
    search = report.get("search_metrics") or {}
    if search:
        lines.append(f"Search API: {search.get('search_api_calls', 0)} lượt / "
                     f"{search.get('search_groups', 0)} nhóm | cache hit/miss: "
                     f"{search.get('cache_hits', 0)}/{search.get('cache_misses', 0)} | "
                     f"dedupe: {search.get('deduped_queries', 0)} | "
                     f"fallback: {search.get('fallback_to_single', 0)}")
    blocked = [candidate for candidate in outcome.candidates if candidate.retry == NOT_RECOMMENDED]
    if blocked:
        lines.append("Không đề xuất Sync (NOT_RECOMMENDED — cần sửa cấu hình/nguồn): "
                     + ", ".join(f"{candidate.question_id} [{candidate.code}]" for candidate in blocked))
    return "\n".join(lines) + "\n"


def _handle_sync_candidates(outcome: Any, items: list[PreparedQuestion], args: Any, settings: Settings,
                            stores: list[Any], client: Any, results: dict[str, dict],
                            metrics: dict, file_key: str) -> None:
    items_by_id = {item.question.id: item for item in items}
    candidates = [c for c in outcome.candidates if c.question_id in items_by_id]
    if not candidates:
        return
    for candidate in candidates:
        if candidate.retry == NOT_RECOMMENDED:
            results[candidate.question_id] = error_result(
                items_by_id[candidate.question_id], f"{candidate.code}: {candidate.detail}")
    runnable = [c for c in candidates if c.retry != NOT_RECOMMENDED]
    metrics["sync_candidates"] = len(runnable)
    if not runnable:
        return
    approved = bool(getattr(args, "sync_failed", False))
    if not approved:
        approved = _request_sync_consent(len(runnable), file_key)
    if not approved:
        for candidate in runnable:
            results[candidate.question_id] = error_result(
                items_by_id[candidate.question_id], f"{candidate.code}: {candidate.detail}")
        return
    singles = [make_requests([items_by_id[candidate.question_id]], settings, args.formula_mode)[0]
               for candidate in runnable]
    metrics["sync_questions"] = metrics.get("sync_questions", 0) + len(singles)
    results.update(solve_sync(client, singles, settings, args.formula_mode, stores,
                              metrics=metrics, file_key=file_key))
    log_event(file_key, "batch", "skip", counts={"sync_candidates": len(singles)})


def _format_summary(questions: list, results: dict[str, dict], metrics: dict) -> str:
    total = len(questions)
    passed = sum(1 for row in results.values() if row.get("status") in {"verified", "ai_only"})
    errors = sum(1 for row in results.values() if row.get("status") == "error")
    warnings = metrics.get("warning_questions", 0) + sum(
        1 for row in results.values() if row.get("status") == "conflict")
    lines = ["", "TỔNG KẾT CHẨN ĐOÁN",
             f"Tổng: {total} câu | {max(0, total - metrics.get('image_unprocessed', 0))} giải tự động | "
             f"{metrics.get('image_unprocessed', 0)} câu hình (bỏ qua, cần giải tay)",
             f"Tổng câu: {total} | PASS: {passed} | WARNING: {warnings} | "
             f"ERROR: {errors} | câu hình chưa xử lý: {metrics.get('image_unprocessed', 0)}",
             f"Batch request: {metrics.get('batch_requests', 0)} | PASS: {metrics.get('batch_pass', 0)} | "
             f"output thiếu: {metrics.get('batch_missing', 0)} | "
             f"thiếu/lỗi: {metrics.get('batch_requests', 0) - metrics.get('batch_pass', 0)} | "
             f"incomplete: {metrics.get('batch_incomplete', 0)} | parse lỗi: {metrics.get('batch_parse', 0)} | "
             f"JSONL hỏng: {metrics.get('batch_corrupted', 0)}",
             f"Câu lỗi validation: {metrics.get('question_errors', 0)} | lỗi request: {metrics.get('request_errors', 0)} | "
             f"dữ liệu vào thiếu phương án: {metrics.get('input_incomplete', 0)} | "
             f"retry: {metrics.get('retries', 0)}",
             f"Sync candidates: {metrics.get('sync_candidates', 0)} | đã chạy Sync: {metrics.get('sync_questions', 0)}",
             f"Search API: {metrics.get('search_api_calls', 0)} lượt / {metrics.get('search_groups', 0)} nhóm | "
             f"cache hit/miss: {metrics.get('cache_hits', 0)}/{metrics.get('cache_misses', 0)} | "
             f"dedupe: {metrics.get('deduped_queries', 0)} | fallback từng câu: {metrics.get('fallback_to_single', 0)} | "
             f"kết quả: {metrics.get('search_results', 0)} | câu: {total}",
             f"Token batch: {metrics.get('batch_input_tokens', 0)}/{metrics.get('batch_output_tokens', 0)} | "
             f"sync: {metrics.get('sync_input_tokens', 0)}/{metrics.get('sync_output_tokens', 0)} | "
             f"review: {metrics.get('review_input_tokens', 0)}/{metrics.get('review_output_tokens', 0)}"]
    return "\n".join(lines) + "\n"


def _warn_duplicates(bank_path: Path, exam_id: str, questions: list) -> None:
    if not bank_path.is_file():
        return
    try:
        bank = json.loads(bank_path.read_text(encoding="utf-8"))
        previous = bank.get("questions", [])
        if not isinstance(previous, list):
            return
    except (OSError, ValueError, AttributeError):
        return
    def key(stem: str, options: list[str]) -> tuple[str, tuple[str, ...]]:
        normalize = lambda text: re.sub(r"\s+", " ", unicodedata.normalize("NFC", str(text))).strip().casefold()
        return normalize(stem), tuple(normalize(re.sub(r"^[A-D]\s*[.)]\s*", "", o)) for o in options)
    old = {}
    for q in previous:
        if not isinstance(q, dict) or q.get("exam_id") == exam_id or not isinstance(q.get("options"), list):
            continue
        options = [str(o.get("text", "")) for o in q["options"] if isinstance(o, dict)]
        old.setdefault(key(q.get("stem", ""), options), set()).add(str(q.get("exam_id", "")))
    duplicates = {other for q in questions for other in old.get(key(q.stem, q.options), set()) if other}
    if duplicates:
        print("Cảnh báo: có câu trùng nội dung với đề " + ", ".join(sorted(duplicates)) + ".")


def _cost(metrics: dict, model: str) -> str:
    if model != "gpt-6-luna":
        return "chưa có bảng giá cho model này"
    input_tokens = metrics.get("input_tokens", 0) - 0.5 * metrics.get("batch_input_tokens", 0)
    output_tokens = metrics.get("output_tokens", 0) - 0.5 * metrics.get("batch_output_tokens", 0)
    amount = (input_tokens * 0.10 + output_tokens * 0.50) / 1_000_000
    return f"~${amount:.6f} tiền token chuẩn, chưa tính lưu trữ và chiết khấu cache"


def _new_openai_client() -> OpenAI:
    # Retry do SDK không đi qua metrics/diagnostic; chỉ retry trong solve_sync.
    return OpenAI(timeout=180.0, max_retries=0)


def _batch_questions(state: dict) -> dict[str, dict]:
    """Đọc nội dung câu hỏi của batch đã gửi từ file jsonl đã lưu."""
    try:
        lines = Path(str(state.get("input_path") or "")).read_text(encoding="utf-8").splitlines()
    except (OSError, ValueError):
        return {}
    questions: dict[str, dict] = {}
    for line in lines:
        try:
            payload = json.loads(json.loads(line)["body"]["input"][1]["content"][0]["text"])
        except (ValueError, TypeError, KeyError, IndexError):
            continue
        for item in payload.get("questions") or []:
            if isinstance(item, dict) and item.get("id"):
                questions[str(item["id"])] = item
    return questions


def _batch_content_diff(state: dict, questions: list, settings: Settings) -> str:
    """Mô tả phần đã đổi so với nội dung batch đang chạy; chuỗi rỗng nghĩa là khớp."""
    sent = _batch_questions(state)
    if not sent:
        return ""
    sent_groups: dict[str, int] = {}
    for custom_id, ids in (state.get("custom_ids") or {}).items():
        match = re.search(r"__g(\d+)__", str(custom_id))
        if not match or not isinstance(ids, list):
            continue
        for question_id in ids:
            sent_groups[str(question_id)] = int(match.group(1))
    changed: list[str] = []
    moved: list[str] = []
    for question in questions:
        previous = sent.get(question.id)
        if previous is None:
            continue
        same_text = (unicodedata.normalize("NFC", str(previous.get("stem") or ""))
                     == unicodedata.normalize("NFC", question.stem)
                     and [unicodedata.normalize("NFC", str(option)) for option in previous.get("options") or []]
                     == [unicodedata.normalize("NFC", option) for option in question.options])
        group = classify_question(question, settings.long_stem_words, settings.long_option_words)[0]
        if not same_text:
            changed.append(question.id)
        if sent_groups.get(question.id) not in (None, group):
            moved.append(question.id)
    if not changed and not moved:
        return ""
    parts = [f"{len(changed)} câu đổi nội dung"] if changed else []
    if moved:
        parts.append(f"{len(moved)} câu đổi nhóm")
    ids = list(dict.fromkeys(changed + moved))
    preview = ", ".join(ids[:5]) + ("…" if len(ids) > 5 else "")
    return f"Đề đã khác batch đang chạy ({', '.join(parts)}: {preview})."


def _cancel_running_batch(client: Any, state_path: Path, file_key: str) -> None:
    status = cancel_batch(client, state_path, file_key)
    if not status:
        print("Không có batch đang chạy để hủy.")
        return
    print(f"Đã hủy batch ({status}); chưa xuất file và không gửi batch mới. "
          "Chạy lại lệnh này để gửi batch với nội dung hiện tại.")


def _pending_batch_states() -> list[Path]:
    """Tìm mọi batch còn dang dở trong cache, không chỉ batch mới nhất."""
    base = common.ROOT_DIR / ".cache" / "exam_gpt"
    if not base.is_dir():
        return []
    states = []
    for state_path in sorted(base.glob("**/batch_state.json")):
        try:
            state = _read_state(state_path)
        except ValueError as exc:
            raise RuntimeError(f"Không đọc được trạng thái batch {state_path}: {exc}") from exc
        needs_report = (state.get("status") == "finished_unresolved"
                        and not Path(str(state.get("batch_report_path") or "")).is_file())
        if state.get("status") in _ACTIVE or needs_report:
            states.append(state_path)
    return states


def _exam_label(state_path: Path) -> str:
    file_key = state_path.parent.parent.name
    stem = re.sub(r"__[0-9a-f]{8}$", "", file_key)
    return stem.rsplit("__", 1)[-1] or file_key


def _book_label(state_path: Path, state: dict) -> str:
    names = book_display_names(state, state_path)
    return ", ".join(name for name in names if name) or "không rõ"


def _batch_sync_labels(state_path: Path) -> tuple[str, str]:
    state = _read_state(state_path)
    return _exam_label(state_path), _book_label(state_path, state)


def _saved_status(outcome: Any) -> str:
    report = getattr(outcome, "report", {}) or {}
    total = int(report.get("requests") or 0)
    passed = int(report.get("pass_requests") or 0)
    return f"đạt {passed}/{total} yêu cầu" if total else "đã đồng bộ"


def _save_batch_report(out_root: Path, state_path: Path, outcome: Any, settings: Settings) -> Path:
    state = _read_state(state_path)
    mapping = state.get("custom_ids") if isinstance(state.get("custom_ids"), dict) else {}
    request_ids = {str(question_id): str(custom_id)
                   for custom_id, question_ids in mapping.items()
                   if isinstance(question_ids, list)
                   for question_id in question_ids}
    input_questions: dict[str, dict] = {}
    if state.get("input_path"):
        for custom_id, request in _saved_input_rows(state).items():
            try:
                body_text = request["body"]["input"][1]["content"][0]["text"]
                payload = json.loads(body_text)
            except (TypeError, KeyError, IndexError, ValueError) as exc:
                raise ValueError(f"Không đọc được câu hỏi trong input batch {custom_id}.") from exc
            if not isinstance(payload, dict):
                raise ValueError(f"Input batch {custom_id} không chứa dữ liệu câu hỏi hợp lệ.")
            for question in payload.get("questions") or []:
                if isinstance(question, dict) and question.get("id"):
                    input_questions[str(question["id"])] = question
    results = dict(getattr(outcome, "results", {}) or {})
    if (not results and state.get("status") == "finished_unresolved"
            and state.get("context") and state.get("input_path")):
        saved_settings = _state_settings(state, settings)
        books = _state_books(state, state_path, saved_settings)
        answers = state.get("answers") if isinstance(state.get("answers"), dict) else {}
        requests = _requests_from_state(
            state, saved_settings, books, _reviewed_questions(state_path), answers,
            state_path.parent.parent.name)
        formula_mode = str((state.get("context") or {}).get("formula_mode") or "calc_only")
        for request in requests:
            for item in request.questions:
                cached = load_result(item, books, saved_settings, formula_mode)
                if cached is not None:
                    results[item.question.id] = cached
    candidates = {
        candidate.question_id: {"code": candidate.code, "retry": candidate.retry,
                                "detail": candidate.detail}
        for candidate in getattr(outcome, "candidates", [])
    }
    saved_candidates = state.get("candidates")
    if isinstance(saved_candidates, list):
        for candidate in saved_candidates:
            if isinstance(candidate, dict) and candidate.get("question_id"):
                candidates.setdefault(str(candidate["question_id"]), candidate)

    question_ids = set(request_ids) | set(results) | set(candidates)
    questions = []
    for question_id in sorted(question_ids):
        result = results.get(question_id)
        row = {"question_id": question_id, "custom_id": request_ids.get(question_id)}
        question = input_questions.get(question_id)
        if question:
            row.update(stem=question.get("stem"), options=question.get("options"))
        if isinstance(result, dict):
            row.update(result)
        else:
            candidate = candidates.get(question_id, {})
            row.update(status="error", answer=None,
                       error_code=candidate.get("code", "BATCH_RESULT_MISSING"),
                       retry=candidate.get("retry"),
                       error_detail=candidate.get(
                           "detail", "Batch không trả kết quả hợp lệ cho câu này."))
        questions.append(row)

    report = getattr(outcome, "report", {}) or {}
    payload = {
        "exam_key": state_path.parent.parent.name,
        "batch_id": state.get("batch_id"),
        "batch_status": state.get("batch_status"),
        "request_count": report.get("requests", 0),
        "passed_request_count": report.get("pass_requests", 0),
        "question_count": report.get("question_count", len(questions)),
        "passed_question_count": report.get("pass_questions", len(results)),
        "error_question_count": sum(row["status"] == "error" for row in questions),
        "questions": questions,
    }
    path = out_root / "batch_reports" / f"{state_path.parent.parent.name}.json"
    write_json(path, payload, reason="lưu báo cáo batch gồm kết quả đạt và lỗi")
    state["batch_report_path"] = str(path)
    write_json(state_path, state, reason="đánh dấu đã xuất báo cáo batch")
    return path


def _render_sync_overview(rows: list[tuple[str, str, str]]) -> None:
    ui.heading("ĐỒNG BỘ BATCH")
    for index, (exam, books, status) in enumerate(rows, start=1):
        ui.console.print(ui.kv_panel(f"Batch {index}", [("Đề", exam), ("Sách", books), ("Kết quả", status)]))


def _resume_batch(client: Any, state_path: Path, file_key: str, settings: Settings) -> Any:
    """Theo dõi batch theo chính sách polling hiện có cho đến khi tải được kết quả."""
    while True:
        # Chờ theo cửa sổ EXAM_GPT_BATCH_WAIT hiện có; batch chạy mãi thì vẫn chờ (Ctrl+C để dừng).
        outcome = resume_pending_batch(client, state_path, file_key, settings)
        if outcome is not None:
            return outcome


def _can_prompt_continue() -> bool:
    return bool(getattr(sys.stdin, "isatty", lambda: False)() and not os.getenv("CI"))


def _ask_continue_sync(exam: str, books: str, process: str) -> bool:
    prompt = (f"Đề: {exam} | Sách: {books} | Tiến trình: {process}. "
              "Bạn có muốn tiếp tục xử lý các đề đã chọn?")
    answer = questionary.confirm(prompt, default=True).ask()
    if answer is None:
        raise ValueError("Đã huỷ đồng bộ các đề.")
    return bool(answer)


def _sync_pending_batches(args: Any, settings: Settings, *, can_continue: bool,
                           out_root: Path | None = None) -> bool:
    """Tải mọi batch còn dang dở về cache trước khi hiển thị đề/sách và hỏi tiếp tục."""
    states = _pending_batch_states()
    if not states:
        return True
    active_states = [path for path in states if _read_state(path).get("status") in _ACTIVE]
    client = None
    if active_states and not os.getenv("OPENAI_API_KEY"):
        raise ValueError("Chưa có OPENAI_API_KEY trong .env; không thể đồng bộ batch.")
    if active_states:
        client = _new_openai_client()
    rows: list[tuple[str, str, str]] = []
    total = len(states)
    for state_path in states:
        exam, books = _batch_sync_labels(state_path)
        try:
            state_client = client if state_path in active_states else None
            outcome = _resume_batch(state_client, state_path, state_path.parent.parent.name, settings)
        except Exception as exc:
            raise RuntimeError(
                f"Đã lưu batch {len(rows)}/{total}. Không đồng bộ được batch của đề {exam}: "
                f"{redact(str(exc))}") from exc
        report_path = _save_batch_report(
            out_root or common.GIAI_DE_DIR, state_path, outcome, settings)
        ui.say(f"Báo cáo batch đã lưu: {report_path}", indent=0)
        rows.append((exam, books, _saved_status(outcome)))
    _render_sync_overview(rows)
    process = "đã đồng bộ hết batch" if len(rows) == total else f"đã đồng bộ batch {len(rows)}/{total}"
    exam_label = "; ".join(dict.fromkeys(row[0] for row in rows))
    book_label = "; ".join(dict.fromkeys(row[1] for row in rows))
    if can_continue and not getattr(args, "yes", False) and _can_prompt_continue():
        return _ask_continue_sync(exam_label, book_label, process)
    ui.say(f"Đề: {exam_label} | Sách: {book_label} | Process: {process}.", indent=0)
    return True


def _run_file(pdf: Path, source: Path, out_root: Path, args: Any, settings: Settings, client: Any,
              selected: list[Path]) -> bool:
    file_key = common.make_file_key(pdf)
    logger = ExamFileLogger(pdf)
    logger_token = activate_logger(logger)
    succeeded = False
    failure: Exception | None = None
    waiting_batch = False
    try:
        log_event(file_key, "exam", "start")
        log_diagnostic(file_key, "pipeline", event="run_start", pdf=str(pdf), source=str(source),
                       mode=args.mode, formula_mode=args.formula_mode,
                       books=[str(path) for path in selected])
        if not os.getenv("OPENAI_API_KEY"):
            loaded = common.load_project_env()
            if not os.getenv("OPENAI_API_KEY"):
                loaded_files = ", ".join(str(path) for path in loaded) or "không có"
                raise ValueError(f"Chưa có OPENAI_API_KEY trong .env (đã nạp: {loaded_files})")
        save_pending_selection(source, selected)
        if client is None:
            try:
                client = _new_openai_client()
            except OpenAIError as exc:
                raise RuntimeError(f"Không thể khởi tạo OpenAI client: {exc}") from exc
        ensure_ocr(pdf)
        state_path = common.ROOT_DIR / ".cache" / "exam_gpt" / file_key / common.file_sha256(pdf) / "batch_state.json"
        if getattr(args, "cancel_batch", False):
            _cancel_running_batch(client, state_path, file_key)
            succeeded = True
            return False
        subject, label = _subject(pdf, args.subject)
        metrics: dict[str, Any] = {
            "search_api_calls": 0, "search_groups": 0, "cache_hits": 0,
            "cache_misses": 0, "deduped_queries": 0, "fallback_to_single": 0,
            "search_results": 0, "input_tokens": 0, "output_tokens": 0, "reused": 0,
            "warning_questions": 0, "question_errors": 0, "request_errors": 0,
            "retries": 0, "fatal_api_errors": 0,
            "sync_candidates": 0, "sync_questions": 0,
            "image_unprocessed": 0, "batch_requests": 0, "batch_pass": 0,
            "batch_incomplete": 0, "batch_parse": 0, "batch_corrupted": 0,
            "batch_missing": 0,
            "review_input_tokens": 0, "review_output_tokens": 0, "input_incomplete": 0}
        manual_review = (not args.no_ai_review and not args.dry_run
                         and not getattr(args, "yes", False) and _can_prompt_continue())
        questions = preprocess_pdf(pdf, ai_review=not args.no_ai_review, force=args.force, ocr_done=True,
                                   review_model=settings.review_model,
                                   review_fallback_model=settings.review_fallback_model,
                                   metrics=metrics, manual_review=manual_review)
        if not questions:
            raise ValueError("Không tìm thấy câu hỏi trong đề.")
        image_questions = [q for q in questions if q.has_image or q.image_error]
        metrics["image_unprocessed"] = len(image_questions)
        stores = ensure_stores(client, selected, settings.chunk_size, settings.chunk_overlap)
        save_selection(source, stores)
        _warn_duplicates(out_root / subject / "bank.json", pdf.stem, questions)
        failures, preserved = (set(q.id for q in questions), {})
        if args.retry_failed:
            failures, preserved = _previous(out_root / subject / f"{pdf.stem}.json", questions, pdf.stem)
            if not failures:
                print(f"{pdf.name}: không có câu lỗi cần chạy lại.")
                succeeded = True
                return False
        pending = pending_ids(state_path)
        finished_unresolved = _read_state(state_path).get("status") == "finished_unresolved"
        if pending and args.mode != "batch" and not args.dry_run:
            raise ValueError("Có batch đang chạy; dùng --mode batch để tiếp tục theo dõi, tránh gửi trùng.")
        batch_context = {"books": [common.file_sha256(path) for path in selected],
                         "settings": asdict(settings), "formula_mode": args.formula_mode}
        if pending and _read_state(state_path).get("context") != batch_context:
            raise ValueError("Sách hoặc cấu hình khác batch đang chạy; dừng để tránh gửi trùng.")
        if pending and not args.dry_run:
            difference = _batch_content_diff(_read_state(state_path), questions, settings)
            if difference:
                raise ValueError(
                    difference + " Dừng để tránh gửi trùng. Muốn lấy kết quả batch cũ: chạy lại với "
                    "--no-ai-review (chỉ đúng khi batch cũ gửi từ bản chưa rà soát). "
                    "Muốn gửi bản hiện tại: --cancel-batch rồi chạy lại.")
        ui.heading(f"ĐỀ: {pdf.name}")
        ui.console.print(ui.kv_panel("THÔNG TIN ĐỀ", [
            ("Đề", pdf.name),
            ("Môn", label),
            ("Chế độ", args.mode),
            ("Câu hỏi", len(questions)),
            ("Sách", ", ".join(store.path.name for store in stores) or "không có"),
            ("Vector store", ", ".join(f"…{store.vector_store_id[-8:]}" for store in stores) or "không có"),
        ], border_style="cyan"))
        results: dict[str, dict] = {}
        items: list[PreparedQuestion] = []
        for q in questions:
            if q.id not in failures:
                continue
            group, kind, _, _ = classify_question(q, settings.long_stem_words, settings.long_option_words,
                                                   file_key=file_key)
            if q.has_image or q.image_error:
                results[q.id] = _image_skip_result(q, 8)
                state = "không tạo được ảnh" if q.image_error or not q.image_path else "cần tự giải"
                print(f"{q.id}: câu có hình, {state}.")
                log_diagnostic(file_key, "pipeline", event="image_not_processed", question_id=q.id,
                              group_id=8, code="IMAGE_NOT_PROCESSED",
                              image_error=q.image_error, image_path=q.image_path,
                              action="ghi answer=null, không tìm kiếm/không gửi model; người dùng tự giải")
                continue
            if len(_labels(q)) < 2:
                results[q.id] = _error(
                    group, "Câu có dưới hai phương án hợp lệ; cần sửa câu hỏi trước khi giải.")
                metrics["input_incomplete"] += 1
                print(f"{q.id}: thiếu phương án hợp lệ, cần sửa tay.")
                log_diagnostic(file_key, "pipeline", event="input_incomplete", question_id=q.id,
                               group_id=group, code="QUESTION_INPUT_INCOMPLETE",
                               action="ghi lỗi dữ liệu vào, không gửi model")
                continue
            item = PreparedQuestion(q, group, kind, [])
            preserve_finished_cache = (args.mode == "batch" and args.force and finished_unresolved
                                       and not getattr(args, "rebatch", False))
            cached = (None if args.dry_run or (args.force and not preserve_finished_cache)
                      or q.id in pending else load_result(item, stores, settings, args.formula_mode))
            if cached:
                results[q.id] = cached
                metrics["reused"] += 1
                log_event(file_key, "cache", "ok", cache="HIT")
                continue
            items.append(item)
        force_ids = {item.question.id for item in items if item.question.id not in pending}
        passages_by_question = search_grouped_questions(
            client, [(item.question, item.group_id, item.kind) for item in items], stores, settings,
            force=bool(args.force), force_ids=force_ids if args.force else None,
            metrics=metrics, file_key=file_key, max_retries=settings.max_retries)
        for item in items:
            item.passages = passages_by_question.get(item.question.id, [])
            log_event(file_key, "search", "ok", cache="MISS", counts={"passages": len(item.passages)})
            if args.dry_run:
                best = max((passage.score for passage in item.passages), default=0.0)
                snippet = item.passages[0].text[:120] if item.passages else "không tìm thấy"
                print(f"{item.question.id}: nhóm {item.group_id}, {item.kind}, "
                      f"điểm {best:.3f}, đoạn: {snippet}")
        requests = make_requests(items, settings, args.formula_mode)
        request_ids = {item.question.id for request in requests for item in request.questions}
        if pending and pending != request_ids:
            raise ValueError("Các câu của batch đang chạy không còn khớp; dừng để tránh gửi trùng.")
        if pending:
            print(f"Đang theo dõi batch cũ: {len(pending)} câu chưa có kết quả, "
                  f"dùng lại {metrics['reused']} câu từ cache; không gửi yêu cầu mới.")
        else:
            print(f"Dự kiến {len(requests)} yêu cầu; dùng lại {metrics['reused']} câu từ cache.")
        if args.dry_run:
            succeeded = True
            return False
        if args.mode == "batch":
            outcome = run_batch(client, requests, settings, args.formula_mode, stores, state_path, file_key,
                                metrics=metrics, context=batch_context,
                                allow_resubmit=bool(getattr(args, "rebatch", False)))
            if outcome is None:
                waiting_batch = True
                succeeded = True
                print("Chưa xuất file kết quả: batch còn chạy. Đây chưa phải là đề đã giải xong.")
                return True
            report = outcome.report or {}
            metrics["batch_requests"] = int(report.get("requests") or 0)
            metrics["batch_pass"] = int(report.get("pass_requests") or 0)
            metrics["batch_incomplete"] = sum(1 for row in report.get("request_errors") or []
                                               if "INCOMPLETE" in str(row.get("code")))
            metrics["batch_parse"] = sum(1 for row in report.get("request_errors") or []
                                          if "PARSE_ERROR" in str(row.get("code")))
            metrics["batch_corrupted"] = len(report.get("corrupted_lines") or [])
            metrics["batch_missing"] = sum(1 for row in report.get("request_errors") or []
                                           if "OUTPUT_MISSING" in str(row.get("code")))
            log_prompt(_format_batch_report(outcome))
            results.update(outcome.results)
            _handle_sync_candidates(outcome, items, args, settings, stores, client, results, metrics, file_key)
        else:
            results.update(solve_sync(client, requests, settings, args.formula_mode, stores, metrics=metrics, file_key=file_key))
        for item in items:
            results.setdefault(item.question.id, error_result(item, "Không có kết quả cho câu này."))
        _print_image_skip_panel(questions, file_key)
        path = _export_exam(pdf, out_root, subject, label, questions, results, preserved=preserved,
                            allow_slug_label=_allows_slug_label(pdf, args.subject))
        reviewed = [(q.id, results[q.id]) for q in questions if q.id in results and
                    (results[q.id]["status"] in {"error", "conflict"} or not results[q.id]["textbook_excerpt"])]
        if reviewed:
            print("Cần soát: " + ", ".join(qid for qid, _ in reviewed))
        missing = sum(not row["textbook_excerpt"] for row in results.values())
        if results and missing / len(results) > 0.3:
            print("Cảnh báo: trên 30% câu không có nguồn; có thể đã chọn nhầm sách.")
        search_line = (
            f"lượt search API: {metrics['search_api_calls']}/{metrics['search_groups']} nhóm | "
            f"cache hit/miss: {metrics['cache_hits']}/{metrics['cache_misses']} | "
            f"dedupe: {metrics['deduped_queries']} | fallback từng câu: {metrics['fallback_to_single']} | "
            f"kết quả: {metrics['search_results']} | câu: {len(questions)}")
        print(f"Đã xuất: {path} | token vào/ra: {metrics['input_tokens']}/{metrics['output_tokens']} | "
              f"{search_line} | USD {_cost(metrics, settings.model)}")
        log_diagnostic(file_key, "retrieval", event="search_metrics",
                       search_api_calls=metrics["search_api_calls"],
                       search_groups=metrics["search_groups"], cache_hits=metrics["cache_hits"],
                       cache_misses=metrics["cache_misses"],
                       deduped_queries=metrics["deduped_queries"],
                       fallback_to_single=metrics["fallback_to_single"],
                       search_results=metrics["search_results"], questions=len(questions))
        summary = _format_summary(questions, results, metrics)
        log_prompt(summary)
        if metrics.get("fatal_api_errors"):
            raise RuntimeError(
                f"Đã xuất kết quả kèm câu lỗi, nhưng lượt chạy thất bại: "
                f"{metrics.get('fatal_api_error_message') or 'lỗi API không thể thử lại'}"
            )
        log_diagnostic(file_key, "pipeline", event="run_end", pdf=str(pdf), exported=str(path),
                       questions=len(questions), mode=args.mode, summary=summary)
        log_event(file_key, "exam", "ok", model=settings.model, counts={"questions": len(questions), "search_api_calls": metrics["search_api_calls"], "search_groups": metrics["search_groups"]},
                  tokens={"input": metrics["input_tokens"], "output": metrics["output_tokens"]})
        logger.write(f"Đã xuất {path}\n")
        succeeded = True
        return False
    except Exception as exc:
        failure = exc
        log_diagnostic(file_key, "pipeline", event="run_error", error_class=type(exc).__name__,
                       message=redact(str(exc)),
                       exported=str(path) if "path" in locals() else None,
                       action=("đã xuất kết quả; đánh dấu lượt chạy thất bại" if "path" in locals()
                               else "dừng run, không xuất kết quả"))
        log_event(file_key, "exam", "error", error_class=type(exc).__name__, message=redact(str(exc)))
        raise
    finally:
        logger.finish(succeeded, failure, waiting_batch)
        restore_logger(logger_token)


def run(args: Any, settings: Settings) -> int:
    inputs, _ = common.resolve_inputs("giai_de_input", common.DE_THI_DIR, args.inputs)
    files = _scan_inputs(inputs)
    out_root, _ = common.resolve_dir("giai_de_output", common.GIAI_DE_DIR, args.out)
    if not os.getenv("OPENAI_API_KEY"):
        common.load_project_env()
    if not getattr(args, "cancel_batch", False):
        try:
            if not _sync_pending_batches(args, settings, can_continue=bool(files), out_root=out_root):
                return 0
        except Exception as exc:
            ui.error("Không đồng bộ được batch trước khi giải đề", str(exc))
            return 1
    if not files:
        print("Không tìm thấy file đề PDF.")
        return 1
    failed = False
    waiting = False
    selections: dict[Path, list[Path] | Exception] = {}
    for pdf, source in files:
        try:
            source_key = source.resolve()
            if source_key not in selections:
                try:
                    selections[source_key] = (
                        select_books(source_key, args.book, yes=args.yes, interactive=sys.stdin.isatty())
                        if os.getenv("OPENAI_API_KEY") else []
                    )
                except Exception as exc:
                    selections[source_key] = exc
            selected = selections[source_key]
            if isinstance(selected, Exception):
                raise selected
            waiting = _run_file(pdf, source, out_root, args, settings, None, selected) or waiting
        except Exception as exc:
            print(f"{type(exc).__name__}: {redact(str(exc))}")
            failed = True
    return 1 if failed else 3 if waiting else 0
