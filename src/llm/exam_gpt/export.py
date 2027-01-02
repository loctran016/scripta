"""Xuất đề, bank và manifest tương thích; chặn ghi khi kiểm tra thất bại."""

import json
import re
import unicodedata
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.core import common
from src.core.quality_check import clean_exam_strings, normalize_nfc
from src.llm.exam_logging import log_print as print
from .preprocess import QuestionItem
from .solve import ANSWER_UNCERTAIN_NOTE
from .storage import copy_asset, write_json
from .validation import validate_exam_data

GROUP_NAMES = {1: "Giải phẫu", 2: "Giải phẫu bệnh", 3: "Mô phôi", 4: "Sinh lý",
               5: "Sinh lý bệnh", 6: "Dược lý", 7: "Lâm sàng (Câu dài)", 8: "Hình ảnh"}
_EXAM_REQUIRED = {"exam_id", "cohort", "subject", "subject_label", "title",
                  "default_time_sec", "question_count", "questions"}
_QUESTION_REQUIRED = {"id", "exam_id", "cohort", "num", "group_id", "group_name",
                      "stem", "options", "answer", "status", "legacy_key", "student_note",
                      "hint", "formula_work", "explanation", "textbook_excerpt", "note_ref",
                      "image", "_huong_dan", "image_path"}


def _read(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, UnicodeError) as exc:
        raise ValueError(f"Không đọc được JSON hiện có: {path.name}") from exc


def _options(values: list[str]) -> list[dict[str, str]]:
    result = []
    for value in values:
        match = re.match(r"^\s*([A-D])\s*[.)]\s*(.*)$", value, re.I)
        if match:
            result.append({"key": match.group(1).upper(), "text": match.group(2).strip()})
    return result


def _cohort(pdf_path: Path) -> str:
    match = re.search(r"(?:^|[^A-Za-z0-9])(Y\d{2,4})(?:[^0-9]|$)", pdf_path.stem, re.I)
    return match.group(1).upper() if match else ""


def _export_exam(pdf_path: Path, out_root: Path, subject: str, subject_label: str,
                 questions: list[QuestionItem], results: dict[str, dict[str, Any]],
                 preserved: dict[str, dict[str, Any]] | None = None,
                 allow_slug_label: bool = False) -> Path:
    exam_id = unicodedata.normalize("NFC", pdf_path.stem)
    cohort = _cohort(pdf_path)
    used: set[str] = set()
    exported = []
    assets: list[tuple[Path, Path]] = []
    validation_ids: set[str] = set()
    preserved = preserved or {}
    subject_dir = out_root / subject
    for q in questions:
        base = f"{exam_id}_Q{q.q_num}"
        item_id, suffix = base, 1
        while item_id in used:
            item_id = f"{base}_{suffix}"
            suffix += 1
        used.add(item_id)
        if item_id in preserved:
            exported.append(preserved[item_id])
            continue
        validation_ids.add(item_id)
        result = results.get(q.id)
        if result is None:
            raise ValueError(f"Câu {item_id} chưa có kết quả; không xuất.")
        if not isinstance(result, dict) or not {"group_id", "answer", "status"}.issubset(result):
            raise ValueError(f"Câu {item_id} thiếu trường bắt buộc.")
        if type(result["group_id"]) is not int or result["group_id"] not in GROUP_NAMES:
            raise ValueError(f"Câu {item_id} có group_id ngoài 1..8.")
        image = None
        if q.image_path:
            source = Path(q.image_path)
            if not source.is_absolute():
                source = common.ROOT_DIR / source
            if not source.is_file():
                raise ValueError(f"Không tìm thấy ảnh của câu {q.id}")
            image = f"assets/{exam_id}_{source.name}"
            assets.append((source, subject_dir / image))
        exported.append({"id": item_id, "exam_id": exam_id, "cohort": cohort,
                         "num": int(q.q_num) if str(q.q_num).isdigit() else q.q_num,
                         "group_id": result["group_id"], "group_name": GROUP_NAMES[result["group_id"]],
                         "stem": q.stem, "options": _options(q.options), "answer": result["answer"],
                         "status": result["status"], "legacy_key": q.raw_key or None,
                         "student_note": q.student_note or None, "hint": result.get("hint"),
                         "formula_work": result.get("formula_work"), "explanation": result.get("explanation"),
                         "textbook_excerpt": result.get("textbook_excerpt"), "note_ref": result.get("note_ref"),
                         "image": image, "_huong_dan": result.get("_huong_dan"),
                         "image_path": q.image_path})
    payload = normalize_nfc(clean_exam_strings({"exam_id": exam_id, "cohort": cohort, "subject": subject,
              "subject_label": subject_label, "title": exam_id, "default_time_sec": 3600,
              "question_count": len(exported)}))
    cleaned = []
    for source in exported:
        if source["id"] in preserved:
            cleaned.append(source)
        else:
            question = normalize_nfc(clean_exam_strings(source))
            question["textbook_excerpt"] = normalize_nfc(source["textbook_excerpt"])
            cleaned.append(question)
    payload["questions"] = cleaned
    # Các câu cũ được giữ nguyên, không chạy lại kiểm định dữ liệu cũ.
    validation_payload = dict(payload, questions=[q for q in payload["questions"] if q["id"] in validation_ids])
    if not _EXAM_REQUIRED.issubset(validation_payload):
        raise ValueError("Đề thiếu trường bắt buộc.")
    warned_ids = set()
    for question in validation_payload["questions"]:
        if not _QUESTION_REQUIRED.issubset(question):
            raise ValueError(f"Câu {question.get('id', '?')} thiếu trường bắt buộc.")
        qid = question["id"]
        if type(question["group_id"]) is not int or question["group_id"] not in GROUP_NAMES:
            raise ValueError(f"Câu {qid} có group_id ngoài 1..8.")
    warnings = validate_exam_data(validation_payload, allow_slug_label=allow_slug_label)
    for warning in warnings:
        print(f"[VALIDATION] ⚠ {warning}", flush=True)
    warned_ids.update(
        question["id"] for index, question in enumerate(validation_payload["questions"])
        if any(warning.startswith(f"{question['id']}:") or
               warning.startswith(f"$.questions[{index}]") for warning in warnings)
    )
    bank, manifest = _merge_bank(subject_dir, payload, out_root, warned_ids=warned_ids)
    # Cảnh báo nội dung cần soát không chặn xuất; lỗi cấu trúc đã được chặn phía trên.
    for source, destination in assets:
        copy_asset(source, destination)
    exam_path = subject_dir / f"{exam_id}.json"
    write_json(exam_path, payload, reason="xuất kết quả đề thi")
    write_json(subject_dir / "bank.json", bank, reason="cập nhật ngân hàng câu hỏi")
    write_json(out_root / "exams-manifest.json", manifest, reason="cập nhật danh mục đề thi")
    return exam_path


def _merge_bank(subject_dir: Path, payload: dict[str, Any], out_root: Path,
                *, warned_ids: set[str] | None = None) -> tuple[dict, dict]:
    old_bank = _read(subject_dir / "bank.json", {})
    if not isinstance(old_bank, dict):
        raise ValueError("bank.json hiện có không hợp lệ")
    exam_id = payload["exam_id"]
    old_exams = old_bank.get("exams", [])
    old_questions = old_bank.get("questions", [])
    if not isinstance(old_exams, list) or not isinstance(old_questions, list):
        raise ValueError("bank.json hiện có không đúng cấu trúc")
    exams = [entry for entry in old_exams if not isinstance(entry, dict) or entry.get("exam_id") != exam_id]
    questions = [q for q in old_questions if not isinstance(q, dict) or q.get("exam_id") != exam_id]
    exams.append({"exam_id": exam_id, "cohort": payload["cohort"], "title": payload["title"],
                  "default_time_sec": 3600, "question_count": payload["question_count"]})
    questions.extend(payload["questions"])
    bank = {"subject": payload["subject"], "subject_label": payload["subject_label"],
            "updated_at": datetime.now(timezone.utc).isoformat(), "total_questions": len(questions),
            "exams": exams, "questions": questions}
    manifest = _generate_exams_manifest(out_root, payload, warned_ids=warned_ids)
    return bank, manifest


def _generate_exams_manifest(out_root: Path, payload: dict[str, Any],
                             *, warned_ids: set[str] | None = None) -> dict:
    manifest = _read(out_root / "exams-manifest.json", {"subjects": []})
    if not isinstance(manifest, dict) or not isinstance(manifest.get("subjects"), list):
        raise ValueError("Manifest hiện có không đúng cấu trúc")
    subjects = manifest["subjects"]
    subject = next((s for s in subjects if isinstance(s, dict) and s.get("subject") == payload["subject"]), None)
    if subject is None:
        subject = {"subject": payload["subject"], "subject_label": payload["subject_label"], "exams": []}
        subjects.append(subject)
    if not isinstance(subject.get("exams"), list):
        raise ValueError("Danh sách đề trong manifest không hợp lệ")
    questions = payload["questions"]
    counts = Counter(str(q.get("group_id", "")) for q in questions)
    needs_review = [q.get("id", "") for q in questions
                    if q.get("status") in {"error", "conflict"}
                    or ANSWER_UNCERTAIN_NOTE in str(q.get("explanation") or "")
                    or len(q.get("options") or []) < 2 or not q.get("textbook_excerpt")
                    or q.get("id") in (warned_ids or set())]
    entry = {"exam_id": payload["exam_id"], "cohort": payload["cohort"], "title": payload["title"],
             "default_time_sec": payload["default_time_sec"], "question_count": len(questions),
             "group_counts": dict(counts), "conflict_count": sum(q.get("status") == "conflict" for q in questions),
             "needs_review": needs_review}
    subject["exams"] = [e for e in subject["exams"] if not isinstance(e, dict) or e.get("exam_id") != payload["exam_id"]]
    subject["exams"].append(entry)
    return manifest
