"""Kiểm định dữ liệu mới; cho phép nhãn suy từ slug đầu vào khi được yêu cầu."""
import re
import unicodedata
from typing import Any
from src.core.quality_check import clean_exam_text, contains_watermark

def validate_exam_data(exam_data: dict[str, Any], *, allow_slug_label: bool = False) -> list[str]:
    """Cổng kiểm tra trước khi ghi/ex gộp JSON; trả danh sách vấn đề."""
    warnings: list[str] = []

    subject = str(exam_data.get("subject") or "")
    subject_label = str(exam_data.get("subject_label") or "")
    if subject and unicodedata.normalize("NFC", subject) != subject:
        warnings.append("subject chứa chuỗi không chuẩn NFC")
    if subject and (
        "--" in subject
        or any(unicodedata.category(ch) == "Mn" for ch in subject)
    ):
        warnings.append("subject chứa dấu gạch kép hoặc ký tự NFD")
    if not allow_slug_label and subject_label == subject.replace("-", " ").title():
        warnings.append("subject_label có dấu hiệu bị suy ngược/bị title-case từ subject")

    def walk(value: Any, path: str) -> None:
        if isinstance(value, str):
            if unicodedata.normalize("NFC", value) != value:
                warnings.append(f"{path}: chuỗi chưa chuẩn NFC")
            if contains_watermark(value):
                warnings.append(f"{path}: còn chứa watermark")
        elif isinstance(value, list):
            for index, item in enumerate(value):
                walk(item, f"{path}[{index}]")
        elif isinstance(value, dict):
            for key, item in value.items():
                walk(item, f"{path}.{key}")

    walk(exam_data, "$")
    for index, question in enumerate(exam_data.get("questions", []) or [], start=1):
        if not isinstance(question, dict):
            warnings.append(f"Câu Q{index}: dữ liệu câu hỏi không phải object")
            continue
        qid = str(question.get("id") or f"Q{index}")
        options = question.get("options")
        if not isinstance(options, list) or len(options) != 4:
            warnings.append(f"{qid}: không đủ 4 phương án")
            continue
        option_by_key: dict[str, str] = {}
        normalized_texts: set[str] = set()
        for option in options:
            if not isinstance(option, dict):
                warnings.append(f"{qid}: phương án không đúng cấu trúc")
                continue
            key = str(option.get("key") or "").strip().upper()
            text = clean_exam_text(option.get("text"))
            if key:
                option_by_key[key] = text
            normalized = re.sub(r"\s+", " ", text).strip().lower()
            if normalized:
                if normalized in normalized_texts:
                    warnings.append(f"{qid}: có phương án trùng nội dung")
                normalized_texts.add(normalized)
            if len(normalized) < 3:
                warnings.append(f"{qid}: phương án {key or '?'} quá ngắn/cụt")
        if set(option_by_key) != {"A", "B", "C", "D"}:
            warnings.append(f"{qid}: thiếu/không đủ khóa phương án A-D")
        note = str(question.get("student_note") or "")
        if note:
            note_norm = re.sub(r"\s+", " ", note).strip().lower()
            for text in normalized_texts:
                if len(text) >= 8 and text in note_norm:
                    warnings.append(f"{qid}: student_note có dấu hiệu chứa nội dung đáp án")

    for warning in warnings:
        print(f"[VALIDATION] ⚠ {warning}", flush=True)
    return warnings

