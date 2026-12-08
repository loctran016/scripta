"""Giao diện dòng lệnh của hệ giải đề mới."""

import argparse
from collections import Counter
from math import ceil
from pathlib import Path

from src.core import common
from .config import load_settings


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Giải đề bằng OpenAI và sách Markdown.")
    parser.add_argument("--in", dest="inputs", nargs="+", help="File hoặc thư mục đề")
    parser.add_argument("--out", help="Thư mục kết quả")
    parser.add_argument("--subject", help="Tên môn học")
    parser.add_argument("--yes", action="store_true", help="Chạy không hỏi xác nhận")
    parser.add_argument("--formula-mode", choices=("calc_only", "all", "off"), default="calc_only", help="Chế độ lời giải phép tính")
    parser.add_argument("--force", action="store_true", help="Bỏ qua bộ nhớ đệm")
    parser.add_argument("--no-ai-review", action="store_true", help="Bỏ rà soát Gemini")
    parser.add_argument("--book", nargs="+", help="File sách Markdown")
    parser.add_argument("--mode", choices=("sync", "batch"), help="Chế độ gửi yêu cầu")
    parser.add_argument("--retry-failed", action="store_true", help="Chỉ chạy lại câu lỗi")
    parser.add_argument("--dry-classify", action="store_true", help="Chỉ phân loại, không gọi API")
    parser.add_argument("--dry-run", action="store_true", help="Dừng sau bước truy xuất sách")
    parser.add_argument("--selftest", action="store_true", help="Kiểm tra API bằng dữ liệu mẫu")
    parser.add_argument("--legacy", action="store_true", help="Dùng hệ giải đề cũ")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    settings = load_settings()
    if args.selftest:
        from .selftest import run_selftest

        return run_selftest(settings)
    if args.dry_classify:
        from .preprocess import classify_question, preprocess_pdf

        inputs, _ = common.resolve_inputs("giai_de_input", common.DE_THI_DIR, args.inputs)
        files: list[Path] = []
        for path in inputs:
            if path.is_dir():
                files.extend(p for p in sorted(path.rglob("*")) if p.is_file()
                             and p.suffix.lower() == ".pdf"
                             and not any(part.startswith(".") for part in p.relative_to(path).parts))
            elif path.is_file() and path.suffix.lower() == ".pdf" and not path.name.startswith("."):
                files.append(path)
        if not files:
            print("Không tìm thấy file đề PDF.")
            return 1
        for path in files:
            print(f"Đề: {path}")
            counts: Counter[tuple[int, str]] = Counter()
            for question in preprocess_pdf(path, ai_review=False):
                group, kind, words, average = classify_question(
                    question, settings.long_stem_words, settings.long_option_words
                )
                counts[(group, kind)] += 1
                print(f"{question.id}: nhóm {group}, {kind}, đề {words} chữ, đáp án trung bình {average:.1f} chữ")
            for (group, kind), count in sorted(counts.items()):
                limit = settings.long_per_request if kind == "long" else settings.short_per_request
                expected = 0 if kind == "image" else ceil(count / limit)
                print(f"Nhóm {group}, {kind}: {count} câu, dự kiến {expected} yêu cầu")
        return 0
    from .pipeline import run

    args.mode = args.mode or settings.mode
    return run(args, settings)
