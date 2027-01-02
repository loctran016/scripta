"""Sao chép và điều chỉnh parser, validator rà soát đề độc lập với legacy."""
from __future__ import annotations

import builtins
import difflib
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import tempfile
import time
import unicodedata
from collections import Counter
from datetime import datetime, timezone
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Optional

import pymupdf as fitz
from src.core import common, ui
from src.core.ai_client import classify_gemini_error, extract_clean_json, parse_list
from src.core.pdf_utils import PDFError, inspect_pdf, open_pdf, split_pdf_chunks
from src.core.prompts import render_prompt
from src.core.quality_check import clean_exam_text, normalize_nfc as _normalize_nfc
from src.llm.exam_logging import log_print as print
from .events import log_diagnostic
from .config import DEFAULT_REVIEW_FALLBACK_MODEL, DEFAULT_REVIEW_MODEL
from .storage import write_json

DEFAULT_IMG_DIR = common.ROOT_DIR / ".cache" / "exam_gpt" / "images"

SECTION_MAP = {
    r"giải\s+phẫu": 1,
    r"giải\s+phẫu\s*bệnh": 2,
    r"(?:mô\s*)?phôi": 3,
    r"sinh\s+lý(?!\s*bệnh)": 4,
    r"sinh\s+lý\s*bệnh": 5,
    r"dược\s+lý|thuốc": 6,
}

SHARED_CTX_RE = re.compile(
    r"^(\d+)\s*câu\s*tiếp\s*theo\s*[:\-]\s*(.+)", re.IGNORECASE
)
SHARED_IMG_RE = re.compile(
    r"^Hình\s*chung\s*câu\s*([\d,\s\-và]+)\s*[:\-]?", re.IGNORECASE
)
# Số thứ tự được phép sát dấu câu; dấu chấm không được theo sau bởi chữ số
# (có hoặc không có khoảng trắng), để không nhận nhầm số thập phân.
Q_START_RE = re.compile(
    r"^(?:Câu\s*)?(\d+)\s*(?::\s*|\)\s*|\.(?!\s*\d)\s*|,(?!\s*\d)\s*)(.+)$",
    re.IGNORECASE,
)
OPT_START_RE = re.compile(r"^([A-D])\s*[.)]\s*(.*)", re.IGNORECASE)

HEADER_FOOTER_RE = re.compile(
    r"^(?:Lưu hành nội bộ|Câu lạc bộ Bồ Câu Xanh.*|Tủ Sách Khoa Y|"
    r"S\.E\.E\. CLUB.*|Tổng hợp.*|From\s*:.*)$",
    re.IGNORECASE,
)
NOISE_SPLIT_RE = re.compile(
    r"(https?://|Giới thiệu về đoạn trích|Lưu hành nội bộ)",
    re.IGNORECASE,
)
ENGLISH_SNIPPET_RE = re.compile(r"^(?:[A-Za-z0-9(),.;:'\"/\-]+\s+){12,}")

IMAGE_HINT_RE = re.compile(
    r"(hình\s*(?:dưới|bên|sau|trên|\d)|siêu âm|sơ đồ|biểu đồ|"
    r"x[\s\-]?quang|\bct\b|\bmri\b|tiêu bản|mũi tên)",
    re.IGNORECASE,
)

# Bắt ý định tính toán thực sự (kể cả cặp cân nặng + chiều cao để tính BMI)
MATH_INTENT_RE = re.compile(
    r"((?<!mạn )(?<!cấp )(?<!giới )(?<!đặc )(?<!thuộc )(?<!vô )(?<!hữu )tính\b"
    r"(?!\s+(?:chất|thấm|kháng|đặc hiệu|trạng|dục|mạng|hình|linh|điểm)))"
    r"|(?:bao nhiêu\s*(?:g|gam|kg|kcal|ml|lít|%|nhịp|lần|tuần|tháng))"
    r"|(?:chuyển hóa cơ bản|\bbmi\b|nhịp tim tối đa|tổng năng lượng|chiếm bao nhiêu"
    r"|xác suất|kiểu gen|tần số alen"
    r"|(?:cân nặng|nặng)\s*\d+(?:[.,]\d+)?\s*kg.*(?:chiều cao|cao)\s*\d"
    r"|(?:chiều cao|cao)\s*\d+(?:[.,]\d+)?\s*m.*(?:cân nặng|nặng)\s*\d)",
    re.IGNORECASE,
)

@dataclass
class QuestionItem:
  id: str
  q_num: str
  stem: str
  options: list[str] = field(default_factory=list)
  raw_key: Optional[str] = None
  student_note: str = ""
  hint_group: Optional[int] = None
  has_image: bool = False
  image_path: Optional[str] = None
  bucket: str = "direct_recall"
  page_idx: int = 0
  start_page_idx: int = 0
  end_page_idx: int = 0
  page_has_img: bool = False
  # Dùng cho bước rà soát trích xuất (không đi vào payload giải đề)
  colored_fragments: list[str] = field(default_factory=list)
  colored_opt_idx: list[int] = field(default_factory=list)
  # True khi nội dung đã được rà soát/sửa -> cache NotebookLM cũ (theo id) không còn tin được
  reviewed: bool = False


def save_page_snapshot(
    doc: fitz.Document, page_idx: int, out_dir: str | Path, q_id: str
) -> str:
  """Render ảnh trang PDF cho câu hỏi có hình ảnh (image_pipeline)."""
  out_path = Path(out_dir)
  out_path.mkdir(parents=True, exist_ok=True)
  img_file = out_path / f"{q_id}_p{page_idx + 1}.png"
  if not img_file.exists():
    pix = doc[page_idx].get_pixmap(dpi=150)
    pix.save(str(img_file))
  return str(img_file)


def _is_watermark(span: dict) -> bool:
  size = span.get("size", 11)
  color = span.get("color", 0)
  r, g, b = (color >> 16) & 255, (color >> 8) & 255, color & 255
  is_faint_gray = (r > 175 and g > 175 and b > 175) and not (
      r == 255 and g == 255 and b == 255
  )
  return size > 22 or is_faint_gray


def _is_highlighted_color(color_int: int) -> bool:
  r, g, b = (color_int >> 16) & 255, (color_int >> 8) & 255, color_int & 255
  return max(r, g, b) - min(r, g, b) > 45 and max(r, g, b) > 100


def _extract_clean_lines(doc: fitz.Document) -> list[dict]:
  extracted = []
  for page_idx, page in enumerate(doc):
    has_page_img = len(page.get_images(full=True)) > 0
    blocks = page.get_text("dict")["blocks"]
    positioned_blocks = sorted(
        (b for b in blocks if b["type"] == 0),
        key=lambda b: (round(b["bbox"][1] / 8), b["bbox"][0]),
    )
    for b in positioned_blocks:
      for line in sorted(b["lines"], key=lambda ln: (ln["bbox"][1], ln["bbox"][0])):
        parts, has_color = [], False
        for span in sorted(line["spans"], key=lambda sp: sp["bbox"][0]):
          if _is_watermark(span):
            continue
          txt = span["text"]
          if txt.strip():
            parts.append(txt)
            if _is_highlighted_color(span.get("color", 0)):
              has_color = True
        full_line = clean_exam_text("".join(parts).strip())
        if full_line:
          extracted.append({
              "text": full_line,
              "colored": has_color,
              "page": page_idx,
              "page_has_img": has_page_img,
          })
  return extracted


def _finalize_question(
    q: QuestionItem,
    doc: Optional[fitz.Document],
    img_out_dir: str | Path,
    shared_img_map: dict[str, int],
) -> None:
  """Chốt nhận diện hình ảnh trên toàn bộ stem đã ghép đủ và xuất ảnh trang PDF."""
  q.stem = clean_exam_text(re.sub(r"\s+", " ", q.stem).strip())
  q.options = [clean_exam_text(re.sub(r"\s+", " ", opt).strip()) for opt in q.options]
  q.student_note = clean_exam_text(q.student_note)
  q.id = _normalize_nfc(q.id)

  if q.q_num in shared_img_map:
    q.has_image = True
    q.page_idx = shared_img_map[q.q_num]
  elif q.page_has_img and IMAGE_HINT_RE.search(q.stem):
    q.has_image = True

  if q.has_image and doc is not None and not q.image_path:
    q.image_path = save_page_snapshot(doc, q.page_idx, img_out_dir, q.id)


def parse_questions(
    lines: list[dict],
    doc: Optional[fitz.Document] = None,
    img_out_dir: str | Path = DEFAULT_IMG_DIR,
) -> list[QuestionItem]:
  questions: list[QuestionItem] = []
  curr_q: Optional[QuestionItem] = None
  curr_group: Optional[int] = None
  shared_ctx: str = ""
  shared_remaining: int = 0
  shared_img_map: dict[str, int] = {}

  for row in lines:
    text = NOISE_SPLIT_RE.split(row["text"])[0].strip()
    if (
        not text
        or text.isdigit()
        or HEADER_FOOTER_RE.match(text)
        or ENGLISH_SNIPPET_RE.match(text)
    ):
      continue

    # 1. Tiêu đề phân môn (GIẢI PHẪU, SINH LÝ, DƯỢC LÝ...)
    clean_sec = text.rstrip(":").strip()
    if len(clean_sec.split()) <= 6:
      matched_sec = False
      for pat, grp_id in SECTION_MAP.items():
        if re.fullmatch(pat, clean_sec, re.IGNORECASE):
          curr_group = grp_id
          matched_sec = True
          break
      if matched_sec:
        continue

    # 2. Dòng dẫn hình chung ("Hình chung câu 102, 103:")
    m_simg = SHARED_IMG_RE.match(text)
    if m_simg:
      for num in re.findall(r"\d+", m_simg.group(1)):
        shared_img_map[num] = row["page"]
      continue

    # 3. Chùm câu hỏi ("4 câu tiếp theo: ...")
    m_shared = SHARED_CTX_RE.match(text)
    if m_shared:
      shared_remaining = int(m_shared.group(1))
      shared_ctx = m_shared.group(2).strip()
      continue

    # 4. Bắt đầu câu hỏi mới
    m_q = Q_START_RE.match(text)
    if m_q:
      if curr_q:
        _finalize_question(curr_q, doc, img_out_dir, shared_img_map)
        questions.append(curr_q)
      q_num, stem_part = m_q.group(1), m_q.group(2).strip()
      if shared_remaining > 0:
        stem_part = f"[{shared_ctx}] {stem_part}"
        shared_remaining -= 1
      curr_q = QuestionItem(
          id=f"Q{q_num}_{len(questions) + 1}",
          q_num=q_num,
          stem=stem_part,
          hint_group=curr_group,
          page_idx=row["page"],
          start_page_idx=row["page"],
          end_page_idx=row["page"],
          page_has_img=row["page_has_img"],
      )
      continue

    if not curr_q:
      continue

    curr_q.end_page_idx = row["page"]

    # 5. Bắt đầu đáp án A/B/C/D
    m_opt = OPT_START_RE.match(text)
    if m_opt:
      letter, opt_body = m_opt.group(1).upper(), m_opt.group(2).strip()
      # Không tách phần đề/lựa chọn thành student_note; chỉ ghi chú thực tế mới nằm ở đây.
      curr_q.options.append(f"{letter}. {opt_body}")
      if row["colored"]:
        curr_q.colored_opt_idx.append(len(curr_q.options) - 1)
        if not curr_q.raw_key:
          curr_q.raw_key = letter
    else:
      if curr_q.options:
        curr_q.options[-1] = f"{curr_q.options[-1]} {text}".strip()
        if row["colored"]:
          last_idx = len(curr_q.options) - 1
          if last_idx in curr_q.colored_opt_idx:
            # Dòng mở đầu option cũng có màu -> cả option là đáp án (xuống dòng).
            if not curr_q.raw_key:
              curr_q.raw_key = curr_q.options[-1][0]
          else:
            # Chỉ dòng nối có màu -> nhiều khả năng là ghi chú, KHÔNG coi là đáp án.
            curr_q.colored_fragments.append(text)
      else:
        curr_q.stem = f"{curr_q.stem} {text}".strip()
        if row["colored"]:
          curr_q.colored_fragments.append(text)

  if curr_q:
    _finalize_question(curr_q, doc, img_out_dir, shared_img_map)
    questions.append(curr_q)
  return questions


# ---------------------------------------------------------------------------
REVIEW_PROMPT_VERSION = "exam-gpt-review-v2"
REVIEW_RETRY_DELAYS = (5.0, 15.0, 45.0)
REVIEW_MIN_SIMILARITY = 0.6
EMPTY_ANSWER_TEXT = "đáp án trống"
_REVIEW_USAGE = {"input": 0, "output": 0}
DUPLICATE_ANSWER_TEXT = "đáp án trùng"

_REVIEW_OPT_RE = re.compile(r"^\s*([A-D])\s*[.)]\s*(.*)$", re.S)
_NUM_TOKEN_RE = re.compile(r"\d+(?:[.,]\d+)?")
_UNIT_TOKEN_RE = re.compile(
    r"(\d+(?:[.,]\d+)?)\s*(mg|mcg|µg|μg|kg|g|ml|dl|l|mmhg|mmol|mol|meq|iu|ui|"
    r"cm|mm|m|%|kcal|gam|lít|giờ|phút|ngày|tuần|tháng|tuổi|năm)(?!\w)",
    re.IGNORECASE,
)


def _cmp_norm(text: str) -> str:
  """Khóa so sánh: bỏ dấu tiếng Việt, hoa/thường, ký tự không phải chữ/số."""
  text = unicodedata.normalize("NFD", text or "").replace("đ", "d").replace("Đ", "D")
  text = "".join(ch for ch in text if not unicodedata.combining(ch))
  return re.sub(r"\W+", "", text.casefold())


def _coverage(new: str, old: str) -> float:
  """Tỉ lệ ký tự của `new` có mặt (đúng thứ tự) trong `old`."""
  a, b = _cmp_norm(new), _cmp_norm(old)
  if not a:
    return 1.0
  if not b:
    return 0.0
  matcher = difflib.SequenceMatcher(None, a, b, autojunk=False)
  return sum(block.size for block in matcher.get_matching_blocks()) / len(a)


def _content_multiset_supported(new_parts: list[str], old_parts: list[str]) -> bool:
  """Mỗi từ mới phải khớp một lần với từ gốc, kể cả khi di chuyển phần văn bản."""
  def tokens(parts: list[str]) -> list[str]:
    text = unicodedata.normalize("NFD", " ".join(parts)).replace("đ", "d").replace("Đ", "D")
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return re.findall(r"[^\W_]+", text.casefold())

  available = Counter(tokens(old_parts))
  for token in tokens(new_parts):
    if available[token]:
      available[token] -= 1
      continue
    candidates = [(difflib.SequenceMatcher(None, token, old).ratio(), old)
                  for old, count in available.items() if count and len(token) >= 4 and len(old) >= 4]
    score, nearest = max(candidates, default=(0.0, ""))
    if score < 0.8:
      return False
    available[nearest] -= 1
  return True


def _numeric_signature(parts: list[str]) -> tuple[Counter, Counter]:
  """Đa tập các số, và các cặp (số, đơn vị y khoa) xuất hiện trong văn bản."""
  nums: Counter = Counter()
  pairs: Counter = Counter()
  for part in parts:
    nums.update(n.replace(",", ".") for n in _NUM_TOKEN_RE.findall(part))
    for number, unit in _UNIT_TOKEN_RE.findall(part):
      pairs[(number.replace(",", "."), unit.casefold())] += 1
  return nums, pairs


def _tidy(text: Any) -> str:
  text = re.sub(r"\s+", " ", str(text or "")).strip()
  return (clean_exam_text(text) or "").strip()


def _merge_notes(old: str, new: str) -> str:
  parts = [p for p in (old.strip(), new.strip()) if p]
  if len(parts) == 2 and _cmp_norm(parts[1]) in _cmp_norm(parts[0]):
    parts = parts[:1]
  return " | ".join(parts)


def _detect_anomalies(
    q: QuestionItem, prev_num: Optional[int], next_num: Optional[int]
) -> list[str]:
  """Gợi ý cơ học (không phải kết luận) để AI chú ý."""
  out: list[str] = []
  try:
    n: Optional[int] = int(q.q_num)
  except ValueError:
    n = None
  if n is not None:
    if prev_num is not None and prev_num != n - 1:
      out.append(f"số thứ tự nhảy: câu trước là {prev_num}, câu này là {n}")
    if next_num is not None and next_num != n + 1:
      out.append(f"số thứ tự nhảy: câu này là {n}, câu sau là {next_num}")
    blob = " ".join([q.stem, *q.options])
    if re.search(rf"(?:^|\s)(?:Câu\s*)?{n + 1}\s*[:.,]\s+\S", blob, re.I):
      out.append(f"nội dung có dấu hiệu chứa câu {n + 1} (nghi câu bị ghép)")
  if len(q.options) != 4:
    out.append(f"có {len(q.options)} lựa chọn (thường là 4)")
  letters = [o[:1] for o in q.options]
  if letters != list("ABCD")[: len(letters)]:
    out.append(f"thứ tự lựa chọn bất thường: {''.join(letters)}")
  for opt in q.options:
    if not opt[3:].strip():
      out.append(f"lựa chọn {opt[:1]} trống")
  if q.colored_fragments:
    out.append("có đoạn chữ màu nghi là ghi chú (trong đề hoặc dòng nối của option)")
  return out


def _request_review_model(
    system: str, user_text: str, files: list[tuple[bytes, str]], model: str, key: str
) -> str:
  from google import genai
  from google.genai import types

  client = genai.Client(api_key=key, http_options=types.HttpOptions(timeout=240_000))
  contents: list[Any] = [
      types.Part.from_bytes(data=data, mime_type=mime) for data, mime in files
  ]
  contents.append(user_text)
  resp = client.models.generate_content(
      model=model,
      contents=contents,
      config=types.GenerateContentConfig(
          system_instruction=system,
          response_mime_type="application/json",
          temperature=0.1,
      ),
  )
  usage = getattr(resp, "usage_metadata", None)
  if usage is not None:
    _REVIEW_USAGE["input"] += int(getattr(usage, "prompt_token_count", 0) or 0)
    _REVIEW_USAGE["output"] += int(getattr(usage, "candidates_token_count", 0) or 0)
  return resp.text or ""


def _gemini_error_code(exc: Exception) -> str:
  if isinstance(exc, TimeoutError) or "timeout" in type(exc).__name__.casefold():
    return "timeout"
  for attr in ("code", "status_code"):
    value = getattr(exc, attr, None)
    if value is not None:
      return str(value)
  match = re.search(
      r"\b(?:HTTP\s*)?([45]\d{2})\b", str(exc), re.IGNORECASE
  )
  if match:
    return match.group(1)
  text = str(exc).upper()
  if "UNAVAILABLE" in text:
    return "503"
  if "INTERNAL" in text or "INTERNAL SERVER ERROR" in text:
    return "500"
  return classify_gemini_error(exc)


def _is_quota_error(exc: Exception) -> bool:
  return bool(re.search(
      r"\bquota\b|daily limit|per[- ]day|quota exceeded",
      str(exc),
      re.IGNORECASE,
  ))


class _ReviewAPIError(RuntimeError):
  def __init__(self, code: str):
    self.code = code
    super().__init__(f"lỗi gọi API ({code})")


class _ReviewBudgetExceeded(RuntimeError):
  pass


def _review_max_attempts() -> int:
  try:
    value = int(os.getenv("EXAM_GPT_REVIEW_MAX_ATTEMPTS", "3"))
    return value if value > 0 else 3
  except ValueError:
    return 3


def _review_chunk_budget() -> float:
  try:
    value = float(os.getenv("EXAM_GPT_REVIEW_CHUNK_BUDGET_SEC", "600"))
    return value if value > 0 else 600.0
  except ValueError:
    return 600.0


def _check_review_budget(deadline: float | None) -> None:
  if deadline is not None and time.monotonic() >= deadline:
    raise _ReviewBudgetExceeded("hết ngân sách thời gian của nhóm trang")


def _call_review_model(
    system: str,
    user_text: str,
  files: list[tuple[bytes, str]],
    model: str,
    keys: list[str],
    fallback_model: Optional[str] = None,
    *,
    role: str = "chính",
    deadline: float | None = None,
) -> str:
  """Retry API trong giới hạn cấu hình cho một model."""
  if not keys:
    raise ValueError("Chưa cấu hình Gemini API key cho bước rà soát.")

  attempts = _review_max_attempts()
  last_exc: Optional[Exception] = None
  key_index = 0
  rotated_keys: set[int] = set()
  for attempt in range(1, attempts + 1):
    _check_review_budget(deadline)
    try:
      response = _request_review_model(system, user_text, files, model, keys[key_index])
      print(
          f"[Gemini Flash - Rà soát PDF] chính/dự phòng={role} lần thử "
          f"{attempt}/{attempts} thành công | model={model}",
          flush=True,
      )
      return response
    except _ReviewBudgetExceeded:
      raise
    except Exception as exc:  # noqa: BLE001
      last_exc = exc
      code = _gemini_error_code(exc)
      if code in {"401", "403"} or (code == "429" and _is_quota_error(exc)):
        rotated_keys.add(key_index)
        next_key = next((index for index in range(len(keys)) if index not in rotated_keys), None)
        if next_key is not None:
          key_index = next_key
      if attempt < attempts:
        delay = REVIEW_RETRY_DELAYS[min(attempt - 1, len(REVIEW_RETRY_DELAYS) - 1)]
        print(f"[Gemini Flash - Rà soát PDF] {role} lần thử {attempt}/{attempts} "
              f"lỗi gọi API ({code}) | chờ {delay:g}s | model={model}", flush=True)
        time.sleep(delay)
        continue
      print(f"[Gemini Flash - Rà soát PDF] {role} lần thử {attempt}/{attempts} "
            f"lỗi gọi API ({code}) | hết số lần thử | model={model}", flush=True)
  raise _ReviewAPIError(_gemini_error_code(last_exc or RuntimeError("unknown"))) from last_exc


def _parse_review_json(raw: str) -> list[dict[str, Any]]:
  data: Any = None
  try:
    data = extract_clean_json(raw)
  except Exception:  # noqa: BLE001
    data = None
  if not isinstance(data, dict):
    try:
      data = json.loads(raw)
    except Exception as exc:  # noqa: BLE001
      raise ValueError("Flash không trả về JSON hợp lệ") from exc
  fixes = data.get("fixes", []) if isinstance(data, dict) else None
  if not isinstance(fixes, list):
    raise ValueError("JSON thiếu trường fixes dạng list")
  return fixes


def _validate_review_items(
    q: QuestionItem, items: Any
) -> tuple[Optional[list[dict[str, Any]]], str]:
  """Chặn các sửa đổi nghi bịa: trả (items sạch, '') hoặc (None, lý do)."""
  if not isinstance(items, list) or not items or len(items) > 3:
    return None, "items không hợp lệ (cần 1-3 phần tử)"
  clean: list[dict[str, Any]] = []
  for it in items:
    if not isinstance(it, dict):
      return None, "item không phải object"
    stem = _tidy(it.get("stem"))
    if not stem:
      return None, "stem rỗng"
    raw_opts = it.get("options")
    if not isinstance(raw_opts, list) or not raw_opts:
      return None, "options không hợp lệ"
    opts: list[str] = []
    for raw in raw_opts:
      m = _REVIEW_OPT_RE.match(str(raw))
      if not m:
        return None, f"lựa chọn sai định dạng: {str(raw)[:30]!r}"
      body = _tidy(m.group(2)) or EMPTY_ANSWER_TEXT
      opts.append(f"{m.group(1).upper()}. {body}")
    letters = [o[0] for o in opts]
    if len(letters) > 4 or letters != list("ABCD")[: len(letters)]:
      return None, f"thứ tự/số lượng lựa chọn sai: {''.join(letters)}"
    q_num = str(it.get("q_num") or q.q_num).strip()
    if not q_num.isdigit():
      return None, f"q_num không hợp lệ: {q_num!r}"
    group_id = it.get("group_id")
    if group_id is not None and (type(group_id) is not int or group_id not in range(1, 7)):
      return None, "group_id phải thuộc 1..6 hoặc null"
    clean.append({
        "q_num": q_num,
        "stem": stem,
        "options": opts,
        "student_note": _tidy(it.get("student_note")),
        "group_id": group_id,
    })

  nums = [c["q_num"] for c in clean]
  if nums[0] != str(q.q_num):
    return None, "phần tử đầu phải giữ q_num gốc"
  if len(set(nums)) != len(nums) or (
      len(nums) > 1 and [int(n) for n in nums] != sorted(int(n) for n in nums)
  ):
    return None, "q_num của các câu tách bị trùng/sai thứ tự"

  old_text = " ".join([q.stem, *q.options, q.student_note])
  new_text = " ".join(
      " ".join([c["stem"], *c["options"], c["student_note"]]) for c in clean
  )
  old_parts = [q.stem, *q.options, q.student_note]
  new_parts = [
      part for c in clean for part in (c["stem"], *c["options"], c["student_note"])
  ]
  old_nums, old_pairs = _numeric_signature(old_parts)
  new_nums, new_pairs = _numeric_signature(new_parts)
  extra_nums, extra_pairs = new_nums - old_nums, new_pairs - old_pairs
  if extra_nums or extra_pairs:
    return None, (
        "số liệu/đơn vị mới hoặc bị đổi so với bản gốc: "
        f"{sorted(extra_nums)} {sorted(extra_pairs)}"
    )
  empty_key = _cmp_norm(EMPTY_ANSWER_TEXT)
  old_bodies = [o[3:] for o in q.options]
  old_sources = [s for s in (q.stem, *old_bodies, q.student_note) if s]
  new_content = [part for c in clean for part in
                 (c["stem"], *(o[3:] for o in c["options"] if _cmp_norm(o[3:]) != empty_key), c["student_note"]) if part]
  if not _content_multiset_supported(new_content, old_sources):
    return None, "nội dung mới không khớp đa tập từ của bản gốc"
  combined_source = " ".join(old_sources)
  for c in clean:
    for part in (c["stem"], c["student_note"]):
      if part and _coverage(part, combined_source) < 0.8:
        return None, "stem hoặc ghi chú chứa nội dung không có trong bản gốc"
  unused = list(old_bodies)
  for c in clean:
    for opt in c["options"]:
      body = opt[3:]
      if _cmp_norm(body) == empty_key:
        continue
      matches = [(i, _coverage(body, src)) for i, src in enumerate(unused)]
      matches.sort(key=lambda pair: pair[1], reverse=True)
      if matches and matches[0][1] >= 0.8:
        unused.pop(matches[0][0])
      elif max((_coverage(body, src) for src in (q.stem, q.student_note)), default=0.0) < 0.8:
        return None, f"lựa chọn {opt[0]} của câu {c['q_num']} không có trong bản gốc"
  old_n, new_n = _cmp_norm(old_text), _cmp_norm(new_text)
  if len(new_n) > len(old_n) * 1.25 + 40:
    return None, "nội dung sau sửa dài bất thường (nghi thêm thông tin)"
  ratio = difflib.SequenceMatcher(None, old_n, new_n).ratio()
  if ratio < REVIEW_MIN_SIMILARITY:
    return None, f"khác bản gốc quá nhiều (similarity={ratio:.2f})"
  return clean, ""


def _infer_key(new_opts: list[str], old_colored: list[str]) -> Optional[str]:
  for opt in new_opts:
    body = _cmp_norm(opt[3:])
    if not body or body == _cmp_norm(EMPTY_ANSWER_TEXT):
      continue
    for old in old_colored:
      if difflib.SequenceMatcher(None, body, _cmp_norm(old[3:])).ratio() >= 0.8:
        return opt[0]
  return None


def _build_reviewed(
    q: QuestionItem, clean: list[dict[str, Any]]
) -> list[QuestionItem]:
  old_colored = [q.options[i] for i in q.colored_opt_idx if i < len(q.options)]
  result: list[QuestionItem] = []
  for k, it in enumerate(clean):
    if len(clean) == 1:
      key = _infer_key(it["options"], old_colored) if old_colored else (
          q.raw_key if q.raw_key in [o[0] for o in it["options"]] else None
      )
      keep_image = q.has_image
    else:
      key = _infer_key(it["options"], old_colored)
      keep_image = q.has_image and bool(IMAGE_HINT_RE.search(it["stem"]))
    result.append(replace(
        q,
        id=q.id if k == 0 else f"{q.id}_s{k + 1}",
        q_num=it["q_num"],
        stem=it["stem"],
        options=it["options"],
        student_note=_merge_notes(q.student_note if k == 0 else "", it["student_note"]),
        hint_group=it.get("group_id") or q.hint_group,
        raw_key=key,
        has_image=keep_image,
        image_path=q.image_path if keep_image else None,
        colored_fragments=[],
        colored_opt_idx=[],
        reviewed=True,
    ))
  return result


def _snap(q: QuestionItem) -> dict[str, Any]:
  return {"q_num": q.q_num, "stem": q.stem, "options": list(q.options),
          "student_note": q.student_note, "raw_key": q.raw_key}


def _dup_key(body: str) -> str:
  """Chuẩn hóa NHẸ để so 'trùng hoàn toàn' (không bỏ dấu câu giữa chữ/số)."""
  return re.sub(r"\s+", " ", body).strip().casefold().rstrip(".;, ")


def mark_duplicate_options(questions: list[QuestionItem]) -> list[dict[str, Any]]:
  """Hai lựa chọn trùng hoàn toàn: giữ 1, các bản còn lại đổi thành 'đáp án trùng'.

  Giữ lại lựa chọn đang được đánh dấu là đáp án (raw_key) nếu nó thuộc nhóm trùng,
  nếu không thì giữ lựa chọn đứng trước. Xử lý bằng quy tắc, không dùng AI.
  """
  empty_key = _dup_key(EMPTY_ANSWER_TEXT)
  dup_prefix = _dup_key(DUPLICATE_ANSWER_TEXT)
  entries: list[dict[str, Any]] = []
  for q in questions:
    groups: dict[str, list[int]] = {}
    for i, opt in enumerate(q.options):
      key = _dup_key(opt[3:])
      if key and key != empty_key and not key.startswith(dup_prefix):
        groups.setdefault(key, []).append(i)
    before = _snap(q)
    changes: list[str] = []
    for indices in groups.values():
      if len(indices) < 2:
        continue
      keep = next((i for i in indices if q.raw_key and q.options[i][:1] == q.raw_key), indices[0])
      for i in indices:
        if i != keep:
          letter, keep_letter = q.options[i][:1], q.options[keep][:1]
          q.options[i] = f"{letter}. {DUPLICATE_ANSWER_TEXT} với {keep_letter}"
          changes.append(
              f"lựa chọn {letter} trùng hoàn toàn với {keep_letter} → "
              f"'{DUPLICATE_ANSWER_TEXT} với {keep_letter}'"
          )
    if changes:
      q.reviewed = True
      entries.append({"type": "duplicate", "source_id": q.id, "changes": changes,
                      "before": before, "after": [_snap(q)]})
  return entries


def classify_question(q: QuestionItem, stem_limit: int, option_limit: int, *,
                      file_key: str | None = None) -> tuple[int, str, int, float]:
  """Phân loại theo hình ảnh và độ dài, không dựa vào từ khóa lâm sàng."""
  stem_words = len(q.stem.split())
  option_words = [len(re.sub(r"^[A-D]\s*[.)]\s*", "", o).split()) for o in q.options]
  average = sum(option_words) / len(option_words) if option_words else 0.0
  if q.has_image:
    return 8, "image", stem_words, average
  if stem_words >= stem_limit and average >= option_limit:
    return 7, "long", stem_words, average
  if q.hint_group in range(1, 7):
    return q.hint_group, "short", stem_words, average
  if file_key:
    log_diagnostic(file_key, "preprocess", event="field_warning", question_id=q.id,
                   code="GROUP_DEFAULTED", hint_group=q.hint_group, assigned_group=4,
                   action="gán nhóm mặc định 4, ghi cảnh báo")
  return 4, "short", stem_words, average


def _review_chunks(questions: list[QuestionItem], page_count: int) -> list[tuple[int, int, list[QuestionItem]]]:
  size = page_count if page_count <= 7 else 4
  if size <= 0:
    return []
  return [(start, min(start + size, page_count), chunk)
          for start in range(0, page_count, size)
          if (chunk := [q for q in questions if start <= q.start_page_idx < min(start + size, page_count)])]


def _pdf_digest(pdf_path: str | Path) -> str:
  return common.file_sha256(pdf_path)


def _ocr_timeout() -> float:
  try:
    value = float(os.getenv("EXAM_GPT_OCR_TIMEOUT", "600"))
    return value if value > 0 else 600.0
  except ValueError:
    return 600.0


def ensure_ocr(pdf_path: str | Path) -> Path:
  """OCR PDF chưa có chữ; sao lưu và ghi nhật ký trước khi thay nguyên tử."""
  source = Path(pdf_path)
  info = inspect_pdf(source)
  if info.error or info.pages_with_text:
    return source
  from src.ingest.ocr_pdfs import ocr_command

  fd, tmp_name = tempfile.mkstemp(prefix=f".{source.stem}-ocr-", suffix=".pdf", dir=source.parent)
  os.close(fd)
  temporary = Path(tmp_name)
  temporary.unlink()
  try:
    command = ocr_command() + ["-l", "vie+eng", "--skip-text", "--output-type", "pdf", str(source), str(temporary)]
    try:
      completed = subprocess.run(command, env=common.tesseract_env(), check=False,
                                 timeout=_ocr_timeout())
    except subprocess.TimeoutExpired:
      print(f"[OCR] Quá thời gian {_ocr_timeout():g}s khi OCR {source.name}; dùng PDF gốc.")
      log_diagnostic(common.make_file_key(source), "preprocess", event="ocr_timeout",
                     code="OCR_TIMEOUT", reason=f"OCR quá thời gian {_ocr_timeout():g}s",
                     action="giữ nguyên PDF gốc, không thay file")
      return source
    if completed.returncode or not temporary.is_file() or inspect_pdf(temporary).error:
      print(f"[OCR] Không OCR được {source.name}; dùng PDF gốc.")
      return source
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    backup_dir = common.ROOT_DIR / ".cache" / "exam_gpt" / "ocr_backups" / common.make_file_key(source)
    backup_dir.mkdir(parents=True, exist_ok=True)
    backup = backup_dir / f"{stamp}.pdf"
    shutil.copy2(source, backup)
    journal = common.ROOT_DIR / "docs" / "DATA_CHANGES.md"
    journal.parent.mkdir(parents=True, exist_ok=True)
    with journal.open("a", encoding="utf-8") as handle:
      handle.write(f"{stamp} | {source} | OCR thay nguyên tử | PDF chưa có chữ | {backup}\n")
    os.replace(temporary, source)
  except (OSError, subprocess.SubprocessError, SystemExit) as exc:
    print(f"[OCR] Lỗi {type(exc).__name__}; dùng PDF gốc.")
  finally:
    temporary.unlink(missing_ok=True)
  return source


def _review_cache_path(pdf_path: Path, source_hash: str) -> Path:
  return common.ROOT_DIR / ".cache" / "exam_gpt" / common.make_file_key(pdf_path) / source_hash / "review.json"


def _atomic_json(path: Path, payload: Any) -> None:
  write_json(path, payload, reason="lưu tiến độ rà soát Gemini")


def _review_fingerprint(questions: list[QuestionItem], source_hash: str, model: str, fallback: str) -> str:
  data = {"questions": [asdict(q) for q in questions], "source": source_hash,
          "model": model, "fallback": fallback, "prompt": REVIEW_PROMPT_VERSION}
  return hashlib.sha256(json.dumps(data, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def _review_question_error(file_key: str | None, question_id: str, code: str, reason: str,
                           raw: Any = None) -> None:
  if not file_key:
    return
  log_diagnostic(file_key, "preprocess", event="review_question_error", question_id=question_id,
                 code=code, reason=reason, raw=raw,
                 action="giữ QuestionItem gốc, không nhận bản sửa")


def _review_one_chunk(chunk: list[QuestionItem], files: list[tuple[bytes, str]], model: str,
                      fallback: str, keys: list[str], *, file_key: str | None = None,
                      successful_ids: set[str] | None = None) -> list[QuestionItem]:
  nums = [int(q.q_num) if q.q_num.isdigit() else None for q in chunk]
  payload = [{"source_id": q.id, "q_num": q.q_num, "stem": q.stem, "options": q.options,
              "student_note": q.student_note, "colored_fragments": q.colored_fragments,
              "hint_group": q.hint_group,
              "anomalies": _detect_anomalies(q, nums[i - 1] if i else None,
                                             nums[i + 1] if i + 1 < len(nums) else None)}
             for i, q in enumerate(chunk)]
  prompt = render_prompt("exam_gpt_review")
  user_text = json.dumps({"questions": payload}, ensure_ascii=False)
  budget_exceeded = False
  for model_index, current_model in enumerate(dict.fromkeys((model, fallback))):
    if not current_model:
      continue
    role = "chính" if model_index == 0 else "dự phòng"
    deadline = time.monotonic() + _review_chunk_budget()
    try:
      raw = _call_review_model(prompt, user_text, files, current_model, keys,
                               role=role, deadline=deadline)
      try:
        fixes = _parse_review_json(raw)
      except (ValueError, TypeError) as exc:
        raise ValueError(f"JSON rà soát hỏng: {exc}") from exc
      qnum_ids: dict[str, list[str]] = {}
      for q in chunk:
        qnum_ids.setdefault(q.q_num.strip(), []).append(q.id)
      expected = {q.id for q in chunk}
      by_id: dict[str, list[dict[str, Any]]] = {}
      unknown: list[str] = []
      for item in fixes:
        if not isinstance(item, dict):
          if file_key:
            log_diagnostic(file_key, "preprocess", event="review_invalid_item",
                           code="REVIEW_ITEM_INVALID", raw_id=None, raw=item,
                           action="bỏ qua mục kết quả không phải object")
          continue
        source_id = item.get("source_id")
        if not isinstance(source_id, str):
          if file_key:
            log_diagnostic(file_key, "preprocess", event="review_invalid_source_id",
                           code="REVIEW_INVALID_SOURCE_ID", raw_id=source_id,
                           action="bỏ qua ID không phải chuỗi; giữ câu gốc tương ứng")
          continue
        target = source_id if source_id in expected else None
        if target is None:
          qnum_match = qnum_ids.get(source_id.strip()) or []
          target = qnum_match[0] if len(qnum_match) == 1 else None
        if target is None:
          unknown.append(source_id)
          continue
        by_id.setdefault(target, []).append(item)
      if file_key:
        for raw_id in dict.fromkeys(unknown):
          log_diagnostic(file_key, "preprocess", event="review_extra_id", source_id=str(raw_id),
                         action="bỏ qua kết quả ID thừa")
      result: list[QuestionItem] = []
      accepted = 0
      for q in chunk:
        fixes_for_q = by_id.get(q.id) or []
        if not fixes_for_q:
          _review_question_error(file_key, q.id, "REVIEW_MISSING_ID", "Thiếu kết quả cho câu")
          result.append(q)
          continue
        if len(fixes_for_q) > 1:
          _review_question_error(file_key, q.id, "REVIEW_DUPLICATE_ID",
                                 "Có nhiều kết quả cùng ID", fixes_for_q[0])
          result.append(q)
          continue
        try:
          clean, reason = _validate_review_items(q, fixes_for_q[0].get("items"))
        except (ValueError, TypeError, KeyError) as exc:
          clean, reason = None, str(exc)
        if clean is None:
          _review_question_error(file_key, q.id, "REVIEW_VALIDATION_ERROR",
                                 reason or "không qua validator", fixes_for_q[0].get("items"))
          result.append(q)
          continue
        try:
          result.extend(_build_reviewed(q, clean))
          accepted += 1
          if successful_ids is not None:
            successful_ids.add(q.id)
        except (KeyError, TypeError, ValueError) as exc:
          _review_question_error(file_key, q.id, "REVIEW_BUILD_ERROR", str(exc), clean)
          result.append(q)
      if chunk and accepted == 0:
        detail = (f"{len(unknown)} ID lạ, vd {', '.join(map(str, unknown[:3]))}"
                  if unknown else "kết quả không qua kiểm tra")
        print(f"[Gemini] Rà soát không dùng được câu nào ({detail}); giữ nguyên bản gốc.")
      return result
    except _ReviewBudgetExceeded:
      budget_exceeded = True
      print(f"[Gemini] {role}: hết ngân sách thời gian; thử model dự phòng nếu có.")
    except _ReviewAPIError as exc:
      print(f"[Gemini] {role}: lỗi gọi API ({exc.code}); chuyển model dự phòng nếu có.")
    except (ValueError, RuntimeError, TypeError, KeyError) as exc:
      print(f"[Gemini] {role}: lỗi cấp nhóm ({exc}); thử model dự phòng nếu có.")
  if budget_exceeded:
    raise _ReviewBudgetExceeded("hết ngân sách thời gian rà soát")
  raise ValueError("Không rà soát được nhóm bằng Gemini")


def review_questions_with_ai(questions: list[QuestionItem], doc: fitz.Document, pdf_path: str | Path,
                             force: bool = False, source_hash: Optional[str] = None, *,
                             model: str | None = None, fallback: str | None = None,
                             metrics: dict | None = None,
                             file_key: str | None = None) -> list[QuestionItem]:
  pdf_path = Path(pdf_path)
  source_hash = source_hash or _pdf_digest(pdf_path)
  model = model or os.getenv("EXAM_GPT_REVIEW_MODEL") or DEFAULT_REVIEW_MODEL
  fallback = fallback or os.getenv("EXAM_GPT_REVIEW_FALLBACK_MODEL") or DEFAULT_REVIEW_FALLBACK_MODEL
  file_key = file_key or common.make_file_key(pdf_path)
  keys = parse_list(os.getenv("GEMINI_API_KEYS", "") + "," + os.getenv("GEMINI_API_KEY", ""))
  if not keys:
    print("[Gemini] Chưa có khóa rà soát; giữ kết quả phân tích ban đầu.")
    return questions
  chunks = _review_chunks(questions, len(doc))
  cache_path = _review_cache_path(pdf_path, source_hash)
  saved: dict[str, dict] = {}
  if not force and cache_path.is_file():
    try:
      cached = json.loads(cache_path.read_text(encoding="utf-8"))
      if isinstance(cached.get("questions"), dict):
        saved = cached["questions"]
    except (OSError, ValueError, AttributeError):
      saved = {}
  usage_base = dict(_REVIEW_USAGE)
  result: list[QuestionItem] = []
  accepted_total = 0
  attempted_total = 0
  with tempfile.TemporaryDirectory(prefix="exam-gpt-review-") as temp_dir:
    paths = ([pdf_path] if len(doc) <= 7 else
             split_pdf_chunks(pdf_path, pages_per_chunk=4, out_dir=temp_dir))
    for start, end, chunk in chunks:
      chunk_results: dict[str, QuestionItem] = {}
      pending: list[QuestionItem] = []
      extras: dict[str, list[QuestionItem]] = {}
      for q in chunk:
        entry = saved.get(q.id)
        expected = _review_fingerprint([q], source_hash, model, fallback)
        if (not force and isinstance(entry, dict) and entry.get("fingerprint") == expected
                and isinstance(entry.get("items"), list)):
          try:
            cached_items = [QuestionItem(**row) for row in entry["items"]]
          except (TypeError, ValueError):
            saved.pop(q.id, None)
          else:
            if cached_items:
              chunk_results[q.id] = cached_items[0]
              extras[q.id] = cached_items[1:]
            else:
              chunk_results[q.id] = replace(q, reviewed=True)
            continue
        pending.append(q)
      if pending:
        attempted_total += len(pending)
        files = [(paths[0 if len(doc) <= 7 else start // 4].read_bytes(), "application/pdf")]
        if end < len(doc) and any(q.end_page_idx >= end for q in chunk):
          files.append((doc[end].get_pixmap(dpi=110).tobytes("png"), "image/png"))
        chunk_failed = False
        successful_ids: set[str] = set()
        try:
          reviewed = _review_one_chunk(pending, files, model, fallback, keys,
                                       file_key=file_key, successful_ids=successful_ids)
        except _ReviewBudgetExceeded:
          print(f"[Gemini] Nhóm trang {start + 1}-{end} hết ngân sách thời gian; giữ bản gốc.")
          reviewed = pending
          chunk_failed = True
        except (OSError, ValueError, RuntimeError) as exc:
          print(f"[Gemini] Nhóm trang {start + 1}-{end} lỗi {type(exc).__name__}; giữ bản gốc.")
          reviewed = pending
          chunk_failed = True
        accepted_total += len(successful_ids)
        by_base: dict[str, list[QuestionItem]] = {}
        for item in reviewed:
          by_base.setdefault(item.id.split("_s", 1)[0], []).append(item)
        changed = False
        for q in pending:
          items = by_base.get(q.id, [q])
          chunk_results[q.id] = items[0]
          extras[q.id] = items[1:]
          if chunk_failed or q.id not in successful_ids:
            continue
          original = asdict(q)
          reviewed_item = asdict(items[0])
          reviewed_item["reviewed"] = original["reviewed"]
          unchanged = len(items) == 1 and reviewed_item == original
          saved[q.id] = {"fingerprint": _review_fingerprint([q], source_hash, model, fallback),
                         "items": [] if unchanged else [asdict(item) for item in items]}
          changed = True
        if changed:
          _atomic_json(cache_path, {"questions": saved})
      for q in chunk:
        result.append(chunk_results.get(q.id, q))
        result.extend(extras.get(q.id, []))
  if attempted_total:
    failed_total = attempted_total - accepted_total
    print(f"[Gemini] Rà soát {attempted_total} câu: {accepted_total} câu có kết quả dùng được, "
          f"{failed_total} câu giữ bản gốc.")
    if failed_total:
      print("        Kiểm tra thủ công các câu giữ bản gốc trước khi gửi batch.")
    if file_key:
      log_diagnostic(file_key, "preprocess", event="review_summary",
                     attempted=attempted_total, accepted=accepted_total,
                     failed=failed_total, action="cảnh báo trước bước kiểm tra tay")
  if metrics is not None:
    metrics["review_input_tokens"] = metrics.get("review_input_tokens", 0) + (_REVIEW_USAGE["input"] - usage_base["input"])
    metrics["review_output_tokens"] = metrics.get("review_output_tokens", 0) + (_REVIEW_USAGE["output"] - usage_base["output"])
  return result


_MANUAL_REVIEW_VERSION = 1
_MANUAL_REVIEW_FILE = "manual_review.json"
_MANUAL_REVIEW_HELP = (
    "Kiểm tra/sửa từng câu: giữ nguyên id; sửa q_num, stem, options (mỗi phần tử dạng 'A. nội dung'), "
    "raw_key (A-D hoặc null), hint_group (1-6 hoặc null). Lưu rồi thoát để tiếp tục."
)


def _manual_cache_path(pdf_path: Path, source_hash: str) -> Path:
  return (common.ROOT_DIR / ".cache" / "exam_gpt" / common.make_file_key(pdf_path)
          / source_hash / _MANUAL_REVIEW_FILE)


def _manual_fingerprint(questions: list[QuestionItem], source_hash: str) -> str:
  data = {"questions": [asdict(q) for q in questions], "source": source_hash,
          "version": _MANUAL_REVIEW_VERSION}
  return hashlib.sha256(json.dumps(data, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def _manual_row(q: QuestionItem) -> dict[str, Any]:
  return {"id": q.id, "q_num": q.q_num, "stem": q.stem, "options": list(q.options),
          "raw_key": q.raw_key, "hint_group": q.hint_group, "student_note": q.student_note}


def _write_manual_file(path: Path, fingerprint: str, questions: list[QuestionItem]) -> None:
  previous = path.read_bytes() if path.is_file() else None
  write_json(path, {"_huong_dan": _MANUAL_REVIEW_HELP, "fingerprint": fingerprint,
                    "questions": [_manual_row(q) for q in questions]},
             reason="lưu câu hỏi để kiểm tra tay")
  if previous is not None and previous != path.read_bytes():
    path.with_name(path.name + ".bak").write_bytes(previous)


def _read_manual_rows(path: Path) -> list[dict[str, Any]]:
  payload = json.loads(path.read_text(encoding="utf-8"))
  rows = payload.get("questions") if isinstance(payload, dict) else None
  if not isinstance(rows, list):
    raise ValueError("file không có danh sách questions")
  return rows


def _apply_manual_rows(questions: list[QuestionItem],
                       rows: list[dict[str, Any]]) -> list[QuestionItem]:
  by_id = {q.id: q for q in questions}
  edited: dict[str, QuestionItem] = {}
  for index, row in enumerate(rows, start=1):
    if not isinstance(row, dict):
      raise ValueError(f"mục {index} không phải object JSON")
    qid = row.get("id")
    if not isinstance(qid, str) or qid not in by_id:
      raise ValueError(f"mục {index} có id lạ: {qid!r}")
    if qid in edited:
      raise ValueError(f"id {qid} bị lặp")
    original = by_id[qid]
    stem = row.get("stem")
    if not isinstance(stem, str) or not stem.strip():
      raise ValueError(f"{qid}: stem rỗng")
    options = row.get("options")
    if not isinstance(options, list) or (not options and not original.has_image):
      raise ValueError(f"{qid}: options phải là danh sách không rỗng")
    for option in options:
      if not isinstance(option, str) or not re.match(r"^\s*[A-D]\s*[.)]\s*\S", option, re.I):
        raise ValueError(f"{qid}: phương án không đúng dạng 'A. nội dung': {option!r}")
    raw_key = row.get("raw_key")
    if raw_key is not None:
      if not isinstance(raw_key, str) or raw_key.strip().upper()[:1] not in {"A", "B", "C", "D"}:
        raise ValueError(f"{qid}: raw_key phải là A-D hoặc null")
      raw_key = raw_key.strip().upper()[:1]
    hint_group = row.get("hint_group")
    if hint_group is not None and (type(hint_group) is not int or hint_group not in range(1, 7)):
      raise ValueError(f"{qid}: hint_group phải là 1-6 hoặc null")
    student_note = row.get("student_note", original.student_note)
    if not isinstance(student_note, str):
      raise ValueError(f"{qid}: student_note phải là chuỗi")
    q_num = row.get("q_num", original.q_num)
    if not isinstance(q_num, str) or not q_num.strip():
      q_num = original.q_num
    edited[qid] = replace(
        original, q_num=_normalize_nfc(q_num).strip(),
        stem=_normalize_nfc(stem).strip(),
        options=[_normalize_nfc(option).strip() for option in options], raw_key=raw_key,
        student_note=_normalize_nfc(student_note), hint_group=hint_group,
        colored_fragments=[], colored_opt_idx=[], reviewed=True)
  missing = [q.id for q in questions if q.id not in edited]
  if missing:
    raise ValueError(f"thiếu câu: {', '.join(missing[:5])}{'…' if len(missing) > 5 else ''}")
  return [edited[q.id] for q in questions]


def open_manual_review(file_path: str | Path) -> bool:
  path = Path(file_path)
  builtins.print(f"[Kiểm tra tay] Tệp cần kiểm tra: {path.name}")
  log_diagnostic(common.make_file_key(path), "preprocess",
                 event="manual_review_open", path=str(path))

  try:
    process = subprocess.Popen(["zed", str(path)])
    return_code = process.poll()
    if return_code is None or return_code == 0:
      return True
  except Exception:
    pass

  system = platform.system()
  is_windows = system == "Windows"
  is_wsl = "microsoft" in platform.release().lower()
  is_linux = system == "Linux" and not is_wsl
  is_macos = system == "Darwin"
  parent = str(path.parent)
  command: list[str] | None = None

  if is_windows or is_wsl:
    if is_wsl:
      try:
        converted = subprocess.run(
            ["wslpath", "-w", parent], capture_output=True, text=True,
            timeout=5, check=False)
        if converted.returncode == 0 and converted.stdout.strip():
          parent = converted.stdout.strip()
      except Exception:
        pass
    command = ["explorer.exe", parent]
  elif is_linux:
    if os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"):
      command = ["xdg-open", parent]
  elif is_macos:
    command = ["open", parent]

  if command is not None:
    try:
      result = subprocess.run(command, timeout=5, check=False)
      if result.returncode == 0:
        return True
    except Exception:
      pass

  relative_path = os.path.relpath(file_path, os.getcwd())
  builtins.print(f"[Kiểm tra tay] Không mở được tự động. Đường dẫn tương đối: {relative_path}")
  builtins.print(f"[Kiểm tra tay] Tên tệp: {path.name}")
  return False


def _open_editor(path: Path) -> None:
  open_manual_review(path)
  ui.ask("Nhấn Enter sau khi kiểm tra xong: ")


def manual_review_questions(questions: list[QuestionItem], pdf_path: str | Path, *,
                            source_hash: str | None = None, enabled: bool = True,
                            force: bool = False) -> list[QuestionItem]:
  """Cho người dùng kiểm tra/sửa câu hỏi sau rà soát bằng micro-editor.

  Bản sửa được lưu theo fingerprint của bản đã rà soát; lần chạy sau dùng lại
  nếu đề và kết quả rà soát không đổi.
  """
  if not questions:
    return questions
  pdf_path = Path(pdf_path)
  source_hash = source_hash or _pdf_digest(pdf_path)
  cache_path = _manual_cache_path(pdf_path, source_hash)
  fingerprint = _manual_fingerprint(questions, source_hash)
  if not force and cache_path.is_file():
    try:
      payload = json.loads(cache_path.read_text(encoding="utf-8"))
      rows = payload.get("questions") if isinstance(payload, dict) else None
      if isinstance(payload, dict) and payload.get("fingerprint") == fingerprint and isinstance(rows, list):
        edited = _apply_manual_rows(questions, rows)
        mark_duplicate_options(edited)
        builtins.print(f"[Kiểm tra tay] Dùng bản đã sửa trước đó: {cache_path.name}")
        return edited
    except (OSError, ValueError, TypeError) as exc:
      print(f"[Kiểm tra tay] File đã lưu không đọc được ({exc}); sẽ tạo lại.")
  if not enabled:
    log_diagnostic(common.make_file_key(cache_path), "preprocess",
                   event="manual_review_skipped", path=str(cache_path))
    builtins.print("[Kiểm tra tay] Bỏ qua kiểm tra thủ công (cần chạy tương tác, không dùng --yes); "
                   f"tệp sẽ tạo khi chạy tương tác: {cache_path.name}")
    return questions
  _write_manual_file(cache_path, fingerprint, questions)
  for attempt in range(3):
    _open_editor(cache_path)
    if not cache_path.is_file():
      print("[Kiểm tra tay] File bị xoá; tạo lại bản trước khi sửa.")
      _write_manual_file(cache_path, fingerprint, questions)
      continue
    try:
      rows = _read_manual_rows(cache_path)
      edited = _apply_manual_rows(questions, rows)
    except (OSError, ValueError, TypeError) as exc:
      print(f"[Kiểm tra tay] File chưa hợp lệ: {exc}")
      if attempt + 1 >= 3:
        raise ValueError(
            f"File kiểm tra tay không hợp lệ sau 3 lần thử: {cache_path.name}") from exc
      ui.ask("Nhấn Enter để mở lại và sửa: ")
      continue
    mark_duplicate_options(edited)
    _write_manual_file(cache_path, fingerprint, edited)
    builtins.print(f"[Kiểm tra tay] Đã lưu bản kiểm tra: {cache_path.name}")
    return edited
  raise ValueError(f"File kiểm tra tay không hợp lệ sau 3 lần thử: {cache_path.name}")


def preprocess_pdf(pdf_path: str | Path, *, ai_review: bool = True, force: bool = False,
                   ocr_done: bool = False, allow_ocr: bool = True,
                   review_model: str | None = None, review_fallback_model: str | None = None,
                   metrics: dict | None = None, manual_review: bool = False) -> list[QuestionItem]:
  source = Path(pdf_path) if ocr_done or not allow_ocr else ensure_ocr(pdf_path)
  source_hash = _pdf_digest(source)
  file_key = common.make_file_key(source)
  with open_pdf(source) as doc:
    questions = parse_questions(_extract_clean_lines(doc), doc=doc,
                                img_out_dir=DEFAULT_IMG_DIR / file_key)
    if questions and ai_review:
      questions = review_questions_with_ai(questions, doc, source, force=force, source_hash=source_hash,
                                           model=review_model, fallback=review_fallback_model,
                                           metrics=metrics, file_key=file_key)
    mark_duplicate_options(questions)
  if questions and ai_review:
    questions = manual_review_questions(questions, source, source_hash=source_hash,
                                        enabled=manual_review, force=force)
  return questions



