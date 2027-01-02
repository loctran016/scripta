# /// script
# requires-python = ">=3.10"
# dependencies = ["notebooklm-py"]
# ///
import sys
from pathlib import Path as _Path
_DOCMINT_REPO_BOOTSTRAP = True
_DOCMINT_ROOT = next((d for d in (_Path(__file__).resolve(), *_Path(__file__).resolve().parents)
                      if (d / ".git").exists()), _Path.cwd())
if str(_DOCMINT_ROOT) not in sys.path:
    sys.path.insert(0, str(_DOCMINT_ROOT))
"""
Nhờ NotebookLM giảng từng bài trong sách, mỗi bài một prompt, lưu mỗi bài thành một file .md.

Danh sách bài: đọc giang_bai.txt trước; nếu file đó chưa có bài nào thì dùng giao_trinh.txt.

Cách chạy (từ thư mục toolkit):
    uv run 4_giang_bai.py --test          # thử bài đầu tiên, in ra màn hình, không lưu
    uv run 4_giang_bai.py                 # chạy toàn bộ danh sách
    uv run 4_giang_bai.py --only 2,5-7    # chỉ chạy bài thứ 2 và 5 đến 7 trong danh sách
    uv run 4_giang_bai.py --obsidian      # chế độ Obsidian (wikilink, frontmatter, note mục lục)

Kết quả: <đầu ra gốc>/giang_bai/01 - <tiêu đề bài>.md ...  (đầu ra gốc mặc định: ket_qua)
"""
import argparse
import asyncio
import random

from src.core import common
from src.core.prompts import render_prompt

# ================= CẤU HÌNH =================
FEATURE_FILES = [common.GIANG_BAI_FILE.name]
OUT_NAME = "giang_bai"
TOM_TAT_MAC_DINH = True       # thêm phần "Tóm tắt nhanh" cuối bài
CAU_HOI_MAC_DINH = True       # thêm phần "Câu hỏi tự kiểm tra" cuối bài
TIMEOUT = 300                 # giây, tối đa chờ một câu trả lời
MAX_RETRY = 3

PROMPT = "giang_bai"
# ============================================


def build_prompt(item, tom_tat, cau_hoi):
    luu_y = ""
    if item["note"]:
        luu_y = f"- Lưu ý riêng cho bài này (hãy ưu tiên làm theo): {item['note']}\n"

    if tom_tat and cau_hoi:
        ket_bai = '- Kết bài bằng "Tóm tắt nhanh" (3-5 gạch đầu dòng) và "Câu hỏi tự kiểm tra".'
    elif tom_tat:
        ket_bai = '- Kết bài bằng "Tóm tắt nhanh" (3-5 gạch đầu dòng), không cần câu hỏi tự kiểm tra.'
    elif cau_hoi:
        ket_bai = '- Kết bài bằng "Câu hỏi tự kiểm tra", không cần phần tóm tắt nhanh.'
    else:
        ket_bai = "- Không cần thêm phần tóm tắt nhanh hay câu hỏi tự kiểm tra ở cuối bài."

    return render_prompt(
        PROMPT, bai=item["title"], luu_y=luu_y, ket_bai=ket_bai
    )


def decide(flags, args):
    tom_tat = TOM_TAT_MAC_DINH and not args.no_tomtat
    cau_hoi = CAU_HOI_MAC_DINH and not args.no_cauhoi
    if "tomtat" in flags:
        tom_tat = True
    if "khongtomtat" in flags:
        tom_tat = False
    if "cauhoi" in flags:
        cau_hoi = True
    if "khongcauhoi" in flags:
        cau_hoi = False
    return tom_tat, cau_hoi


def parse_args():
    ap = argparse.ArgumentParser(description="Giảng bài bằng NotebookLM")
    common.add_common_args(ap)
    ap.add_argument("--no-tomtat", action="store_true", help="không thêm phần tóm tắt nhanh")
    ap.add_argument("--no-cauhoi", action="store_true", help="không thêm câu hỏi tự kiểm tra")
    return ap.parse_args()


async def main():
    args = parse_args()
    nb_id = common.read_notebook_id(args.notebook_id)
    await common.log_active_notebook(nb_id)
    list_path, items = common.resolve_list(FEATURE_FILES, args.file)
    print(f"Danh sách đang dùng: {list_path} ({len(items)} bài)")

    default_out = common.get_out_root() / OUT_NAME
    if args.out_root:
        out_dir, out_default = common.get_out_root(args.out_root) / OUT_NAME, False
    else:
        out_dir, out_default = common.resolve_dir("giang_bai_output", default_out)
    common.announce_default_dirs([("giang_bai_output", out_default)])
    only = common.parse_only(args.only)
    if args.test and not only:
        only = {1}
    delay = common.parse_delay(args.delay)
    state = common.State(out_dir / ".state.json")

    done, skipped, not_found, failed = [], [], [], []

    async with common.notebooklm_client() as client:
        for idx, item in enumerate(items, 1):
            title = item["title"]
            if only and idx not in only:
                continue

            old = state.get_file(title)
            if old and not args.force and not args.test:
                print(f"[{idx}/{len(items)}] Bỏ qua (đã có file): {title}")
                skipped.append(title)
                continue

            tom_tat, cau_hoi = decide(item["flags"], args)
            print(f"[{idx}/{len(items)}] {title}")
            answer = await common.ask_with_retry(
                client, nb_id, build_prompt(item, tom_tat, cau_hoi),
                max_retry=MAX_RETRY, timeout=TIMEOUT)

            if answer is None:
                failed.append(title)
                continue

            if common.looks_not_found(answer):
                print("  CẢNH BÁO: NotebookLM báo không tìm thấy bài này trong nguồn.")
                print("  -> Kiểm tra tên bài có khớp mục lục, và nguồn đã được OCR đủ trang chưa.")
                not_found.append(title)
                continue

            if args.test:
                print("\n" + "=" * 60)
                print(answer)
                print("=" * 60)
                print("Kiểm tra: dấu # có còn không, cấu trúc H1/H2/H3 có bám sách không?")
                return

            path = common.save_markdown(
                out_dir, idx, title, answer,
                strip_cite=args.strip_cite, frontmatter=args.frontmatter,
                tags=["giang-bai"], old_file=old,
                obs=common.make_obs(args, item, "Bài giảng"))
            state.set_file(title, path)
            done.append(title)
            print(f"  -> Đã lưu: {path}")

            await asyncio.sleep(random.uniform(*delay))

    common.finish_obsidian(args, common.get_out_root(args.out_root))
    print("\n==== TỔNG KẾT ====")
    print(f"Xong: {len(done)} | Bỏ qua: {len(skipped)} | Không tìm thấy: {len(not_found)} | Lỗi: {len(failed)}")
    for label, lst in (("Không tìm thấy trong nguồn", not_found), ("Lỗi", failed)):
        if lst:
            print(f"{label} (chạy lại sẽ tự thử lại):")
            for t in lst:
                print("  -", t)
    print("Thư mục kết quả:", out_dir)


if __name__ == "__main__":
    asyncio.run(main())
