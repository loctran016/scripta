"""Giao diện dòng lệnh của hệ giải đề mới."""

import argparse
import os
import sys
from collections import Counter
from math import ceil

import questionary
from src.core import common, ui
from src.llm.exam_logging import log_print as print
from .config import load_settings


def _resolve_formula_mode(args: argparse.Namespace) -> None:
    if args.formula_mode:
        return
    interactive = (getattr(sys.stdin, "isatty", lambda: False)()
                   and getattr(sys.stdout, "isatty", lambda: False)()
                   and not os.getenv("CI"))
    if args.yes or not interactive:
        args.formula_mode = "all"
        return

    choices = {"1": "calc_only", "2": "all", "3": "off"}
    print("Chế độ formula_work:")
    print("  [1] Chỉ câu tính toán")
    print("  [2] Toàn bộ câu hỏi (mặc định)")
    print("  [3] Tắt formula_work")
    while True:
        choice = questionary.select(
            "Chọn chế độ formula_work:",
            choices=[
                questionary.Choice("Chỉ câu tính toán", value="1"),
                questionary.Choice("Toàn bộ câu hỏi (mặc định)", value="2"),
                questionary.Choice("Tắt formula_work", value="3"),
            ],
            default="2",
        ).ask()
        if choice is None:
            raise ValueError("Đã huỷ chọn chế độ formula_work.")
        args.formula_mode = choices[choice]
        return


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Giải đề bằng OpenAI và sách Markdown.")
    parser.add_argument("--in", dest="inputs", nargs="+", help="File hoặc thư mục đề")
    parser.add_argument("--out", help="Thư mục kết quả")
    parser.add_argument("--subject", help="Tên môn học")
    parser.add_argument("--yes", action="store_true",
                        help="Chạy không hỏi xác nhận (bỏ qua cả bước kiểm tra tay bằng micro)")
    parser.add_argument("--formula-mode", choices=("calc_only", "all", "off"),
                        help="Chế độ formula_work (bỏ qua câu hỏi tương tác)")
    parser.add_argument("--force", action="store_true", help="Bỏ qua bộ nhớ đệm")
    parser.add_argument("--no-ai-review", action="store_true", help="Bỏ rà soát Gemini")
    parser.add_argument("--book", nargs="+", help="File sách Markdown")
    parser.add_argument("--mode", choices=("sync", "batch"), help="Chế độ gửi yêu cầu")
    parser.add_argument("--retry-failed", action="store_true", help="Chỉ chạy lại câu lỗi")
    parser.add_argument("--sync-failed", action="store_true",
                        help="Đồng ý chạy Sync cho câu Batch chưa có kết quả hợp lệ")
    parser.add_argument("--rebatch", action="store_true",
                        help="Gửi Batch mới kể cả khi batch trước còn câu chưa xử lý")
    parser.add_argument("--cancel-batch", action="store_true",
                        help="Hủy batch đang chạy rồi dừng, để chạy lại với nội dung hiện tại")
    parser.add_argument("--dry-classify", action="store_true", help="Chỉ phân loại, không gọi API")
    parser.add_argument("--dry-run", action="store_true", help="Dừng sau bước truy xuất sách")
    parser.add_argument("--bm25-report", action="store_true",
                        help="In báo cáo điểm BM25 từ cache, không gọi API")
    parser.add_argument("--selftest", action="store_true", help="Kiểm tra API bằng dữ liệu mẫu")
    parser.add_argument("--legacy", action="store_true", help="Dùng hệ giải đề cũ")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    settings = load_settings()
    if args.bm25_report:
        from .quality import print_bm25_cache_report

        print_bm25_cache_report()
        return 0
    if args.selftest:
        from .selftest import run_selftest

        return run_selftest(settings)
    if args.dry_classify:
        from .preprocess import classify_question, preprocess_pdf
        from .pipeline import _scan_inputs

        inputs, _ = common.resolve_inputs("giai_de_input", common.DE_THI_DIR, args.inputs)
        files = [path for path, _ in _scan_inputs(inputs)]
        if not files:
            print("Không tìm thấy file đề PDF.")
            return 1
        for path in files:
            print(f"Đề: {path}")
            counts: Counter[tuple[int, str]] = Counter()
            for question in preprocess_pdf(path, ai_review=False, allow_ocr=False):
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
    _resolve_formula_mode(args)
    from .pipeline import run

    args.mode = args.mode or settings.mode
    return run(args, settings)
