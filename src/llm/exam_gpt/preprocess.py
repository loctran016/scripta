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
import questionary
from rich.panel import Panel
from rich.text import Text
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
  image_error: bool = False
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
    doc: fitz.Document, page_idx: int, out_dir: str | Path, q_id: str,
    file_key: str | None = None,
) -> str:
  """Render ảnh trang PDF cho câu hỏi có hình ảnh (image_pipeline)."""
  out_path = Path(out_dir)
  out_path.mkdir(parents=True, exist_ok=True)
  prefix = f"{file_key}_" if file_key else ""
  img_file = out_path / f"{prefix}{q_id}_p{page_idx + 1}.png"
  pix = doc[page_idx].get_pixmap(dpi=150)
  image_bytes = pix.tobytes("png")
  if not img_file.exists() or img_file.read_bytes() != image_bytes:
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
  """Chốt nhận diện heuristic hình ảnh trên toàn bộ stem đã ghép đủ."""
  q.stem = clean_exam_text(re.sub(r"\s+", " ", q.stem).strip())
  q.options = [clean_exam_text(re.sub(r"\s+", " ", opt).strip()) for opt in q.options]
  q.student_note = clean_exam_text(q.student_note)
  q.id = _normalize_nfc(q.id)

  if q.q_num in shared_img_map:
    q.has_image = True
    q.page_idx = shared_img_map[q.q_num]
  elif q.page_has_img and IMAGE_HINT_RE.search(q.stem):
    q.has_image = True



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
REVIEW_PROMPT_VERSION = "exam-gpt-review-v3"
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
    has_image = it.get("has_image", q.has_image)
    if type(has_image) is not bool:
      return None, "has_image phải là boolean"
    clean.append({
        "q_num": q_num,
        "stem": stem,
        "options": opts,
        "student_note": _tidy(it.get("student_note")),
        "group_id": group_id,
        "has_image": has_image,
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
    else:
      key = _infer_key(it["options"], old_colored)
    keep_image = it.get("has_image", q.has_image)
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
        image_error=q.image_error if keep_image else False,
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
              "hint_group": q.hint_group, "has_image": q.has_image,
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
          reviewed_items = _build_reviewed(q, clean)
          result.extend(reviewed_items)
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
  for original in questions:
    reviewed_items = [item for item in result
                      if item.id == original.id or item.id.startswith(f"{original.id}_s")]
    changed = [item for item in reviewed_items if item.has_image != original.has_image]
    if changed:
      print("[Gemini] Đề xuất cập nhật cờ hình ảnh sau khi đối chiếu PDF: "
            + "; ".join(f"{item.id}: has_image {original.has_image} → {item.has_image}"
                        for item in changed))
      log_diagnostic(file_key, "preprocess", event="image_flag_review",
                     question_id=original.id, before=original.has_image,
                     after=[item.has_image for item in reviewed_items],
                     action="cập nhật has_image theo rà soát PDF; xác nhận thủ công")
  return result


_MANUAL_REVIEW_VERSION = 2
_MANUAL_REVIEW_FILE = "manual_review.json"
_RAW_RESULT_FILE = "raw_result.json"
_MANUAL_REVIEW_HELP = {
    "muc_dich": "Sửa lỗi OCR bằng cách đối chiếu PDF gốc. TUYỆT ĐỐI không bịa dữ liệu.",
    "nguyen_tac": [
        "Giữ nguyên id, không thêm/xoá phần tử trong 'questions'",
        "Không bịa: nếu không đọc được từ PDF → để placeholder, KHÔNG đoán",
        "Nếu không chắc raw_key → null",
        "Nếu không chắc hint_group → giữ nguyên giá trị hiện tại",
        "Chỉ sửa các field: q_num, stem, options, raw_key, hint_group, student_note",
        "Chỉ sửa 'questions' và _internal.<id>.has_image / page_idx. KHÔNG sửa 'meta', các field _internal khác, 'fingerprint'",
    ],
    "loi_thuong_gap": [
        {"loai": "dinh_chu", "vi_du": "'vềchu chuyển' → 'về chu chuyển'",
         "cach_sua": "Chèn khoảng trắng giữa 2 từ bị dính"},
        {"loai": "lech_dong_vao_stem", "vi_du": "stem chứa 'Thời gian diễn ra kéo dài (10 năm)' vốn là option A",
         "cach_sua": "Tách về đúng option, đối chiếu PDF để xác định"},
        {"loai": "option_trong", "vi_du": "'C.' không có nội dung",
         "cach_sua": "Điền từ PDF; nếu PDF cũng trống → giữ 'C. [không đọc được]'"},
        {"loai": "option_trung", "vi_du": "2 option cùng nội dung",
         "cach_sua": "GIỮ nguyên cả 2 (không tự xoá), để người dùng quyết định"},
        {"loai": "so_sai_ocr", "vi_du": "'25 tuổi' → '2 tuổi' do OCR",
         "cach_sua": "Đối chiếu PDF, sửa lại đúng"},
        {"loai": "ky_tu_nham", "vi_du": "l↔1, O↔0, rn↔m, dấu tiếng Việt sai/thiếu",
         "cach_sua": "Đối chiếu PDF"},
        {"loai": "noi_dung_cau_khac_lan_vao", "vi_du": "stem bị nối thêm nội dung của câu kế tiếp",
         "cach_sua": "Cắt bỏ phần không thuộc câu này"},
    ],
    "quy_tac_field": {
        "id": "string. KHÔNG đổi. Dùng để map kết quả chấm sau này.",
        "q_num": "string số nguyên ≥ 1, KHÔNG được null. Nếu không xác định → giữ giá trị hiện tại.",
        "stem": "string tiếng Việt có dấu. Không chứa prefix A/B/C/D. Không chứa nội dung option.",
        "options": "array[string]. Mỗi phần tử đúng 'A. nội dung' (chữ in hoa + '. ' + nội dung). "
                   "Thứ tự A→D. Loại bỏ khoảng trắng thừa.",
        "raw_key": "'A'|'B'|'C'|'D' hoặc null (đề không công bố đáp án). "
                   "Chỉ 1 ký tự in hoa đơn lẻ, không dấu chấm.",
        "hint_group": "int 1..6 hoặc null. Không tự bịa nhóm nếu đề không có.",
        "student_note": "string, có thể rỗng",
        "has_image": "boolean trong _internal, KHÔNG nằm trong questions. Mặc định lấy từ heuristic. Người dùng có thể sửa trực tiếp trong _internal. Quy tắc xác định: xem mục hinh_anh.",
    },
    "hinh_anh": {
        "ban_chat": "has_image trong _internal là GỢI Ý từ heuristic dò từ khóa (CT, X-quang, siêu âm, hình, mũi tên, biểu đồ, ...). KHÔNG chính xác tuyệt đối. Heuristic có thể dương tính giả (câu nhắc tên xét nghiệm nhưng không hỏi hình) và âm tính giả (câu yêu cầu quan sát hình nhưng dùng từ khác).",
        "quy_tac_xac_dinh": "Đối chiếu PDF gốc. has_image=true khi và chỉ khi: (a) câu yêu cầu người làm quan sát/đọc/phân tích một hình ảnh, biểu đồ, sơ đồ, ảnh scan, ảnh mô học, ảnh lâm sàng; VÀ (b) PDF thực sự có hình minh họa cho câu đó. Chỉ nhắc tên xét nghiệm/hình ảnh trong bệnh sử mà không hỏi về hình → has_image=false.",
        "loi_thuong_gap": [
            {
                "loai": "duong_tinh_gia",
                "vi_du": "Stem: 'Bệnh nhân được chụp CT sọ não, phát hiện xuất huyết. Chẩn đoán?' — có chữ CT nhưng câu hỏi về chẩn đoán lâm sàng, PDF không kèm ảnh",
                "cach_sua": "has_image=false",
            },
            {
                "loai": "am_tinh_gia",
                "vi_du": "Stem: 'Quan sát tiêu bản mô học sau, xác định loại sụn' — heuristic không match nếu không có từ khóa nhưng PDF có ảnh",
                "cach_sua": "has_image=true",
            },
            {
                "loai": "hinh_chung",
                "vi_du": "PDF ghi 'Hình chung câu 102, 103:' ở đầu trang, cả 2 câu đều dùng chung 1 hình → cả 2 has_image=true",
                "cach_sua": "Gán has_image=true cho MỌI câu trong danh sách",
            },
        ],
        "quy_tac_cho_nguoi_dung": "Người dùng PHẢI tự kiểm lại has_image cho từng câu sau khi AI review xong. Đây là field quyết định câu có được giải tự động hay không, nên sai sẽ ảnh hưởng trực tiếp kết quả cuối.",
        "vi_du_dung": {
            "stem": "Quan sát hình ảnh X-quang phổi bên dưới. Xác định dấu hiệu bất thường.",
            "has_image": True,
            "ly_do": "Câu yêu cầu quan sát hình, PDF có ảnh minh họa",
        },
        "vi_du_sai": [
            {
                "stem": "Bệnh nhân được chụp CT sọ não, phát hiện xuất huyết. Chẩn đoán?",
                "has_image": True,
                "ly_do_sai": "Chỉ nhắc CT trong bệnh sử, không yêu cầu quan sát hình, PDF không có ảnh cho câu này",
            },
        ],
        "quy_uoc_ten_file": "Ảnh full-page lưu tại .cache/exam_gpt/images/{file_key}/{file_key}_{q_id}_p{page_idx+1}.png; image_path là đường dẫn tương đối từ repo root.",
    },
    "quy_trinh": [
        "Đọc toàn bộ 'questions' và PDF",
        "Sửa từng câu theo 'loi_thuong_gap' + 'quy_tac_field'",
        "Tự kiểm 5 điều trước khi trả: id unique; q_num ≥ 1 và là số; options đúng prefix A-D; "
        "raw_key ∈ {A,B,C,D,null}; hint_group ∈ {1..6,null}",
        "Trả lại JSON, KHÔNG kèm giải thích ngoài JSON",
    ],
    "vi_du_dung": {
        "id": "Q1_1",
        "q_num": "1",
        "stem": "Nội dung câu hỏi đã được đối chiếu với PDF gốc",
        "options": [
            "A. [nội dung phương án A đã đối chiếu]",
            "B. [nội dung phương án B đã đối chiếu]",
            "C. [nội dung phương án C đã đối chiếu]",
            "D. [nội dung phương án D đã đối chiếu]",
        ],
        "raw_key": None,
        "hint_group": None,
        "student_note": "",
    },
    "vi_du_sai": [
        "options: ['Ảnh hưởng...', ...] → thiếu prefix 'A. '",
        "options: ['A. A. ...'] → lặp prefix",
        "raw_key: 'A.' → có dấu chấm, không hợp lệ",
        "stem chứa 'Thời gian diễn ra kéo dài (10 năm)' → nội dung option lẫn vào stem",
    ],
}

_INTERNAL_DEFAULTS = {
    "has_image": False,
    "image_path": None,
    "image_error": False,
    "bucket": "direct_recall",
    "page_idx": 0,
    "start_page_idx": 0,
    "end_page_idx": 0,
    "page_has_img": False,
}


def _manual_cache_path(pdf_path: Path, source_hash: str | None = None) -> Path:
  return common.ROOT_DIR / ".cache" / "exam_gpt" / common.make_file_key(pdf_path) / _MANUAL_REVIEW_FILE


def _manual_fingerprint(questions: list[QuestionItem], source_hash: str) -> str:
  data = {"questions": [asdict(q) for q in questions], "source": source_hash,
          "version": _MANUAL_REVIEW_VERSION}
  return hashlib.sha256(json.dumps(data, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def _manual_row(q: QuestionItem) -> dict[str, Any]:
  return {"id": q.id, "q_num": q.q_num, "stem": q.stem, "options": list(q.options),
          "raw_key": q.raw_key, "hint_group": q.hint_group, "student_note": q.student_note}


def _manual_internal(q: QuestionItem) -> dict[str, Any]:
  return {name: getattr(q, name) for name in _INTERNAL_DEFAULTS}


def _utc_now() -> str:
  return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _write_manual_file(path: Path, fingerprint: str, questions: list[QuestionItem], *,
                       source_hash: str = "", model_used: str = DEFAULT_REVIEW_MODEL,
                       created_at: str | None = None) -> None:
  now = _utc_now()
  rows = [_manual_row(q) for q in questions]
  write_json(path, {
      "_huong_dan": _MANUAL_REVIEW_HELP,
      "meta": {
          "created_at": created_at or now,
          "last_updated_at": now,
          "source_hash": source_hash,
          "question_count": len(rows),
          "model_used": model_used,
      },
      "questions": rows,
      "_internal": {q.id: _manual_internal(q) for q in questions},
      "fingerprint": fingerprint,
  }, reason="lưu câu hỏi để kiểm tra thủ công")


def _write_raw_result(path: Path, questions: list[QuestionItem], source_hash: str,
                      model: str) -> None:
  write_json(path, {
      "_note": "File này là SNAPSHOT kết quả pipeline (AI review). CHỈ DÙNG ĐỂ SO SÁNH. "
               "Không được đọc/sửa bởi pipeline. Muốn chỉnh sửa, hãy sửa manual_review.json.",
      "meta": {
          "generated_at": _utc_now(),
          "source_hash": source_hash,
          "model": model,
          "question_count": len(questions),
      },
      "questions": [_manual_row(q) for q in questions],
  }, reason="lưu snapshot kết quả rà soát để so sánh")


def _manual_rows_errors(questions: list[QuestionItem],
                        rows: Any, *, check_missing: bool = True) -> list[str]:
  errors: list[str] = []
  if not isinstance(rows, list):
    return ["questions: phải là danh sách"]
  by_id = {q.id: q for q in questions}
  seen: set[str] = set()
  for index, row in enumerate(rows, start=1):
    if not isinstance(row, dict):
      errors.append(f"mục {index}: phải là object JSON")
      continue
    qid = row.get("id")
    if not isinstance(qid, str) or qid not in by_id:
      errors.append(f"mục {index}, id: không khớp câu hỏi nào ({qid!r})")
      continue
    if qid in seen:
      errors.append(f"{qid}, id: bị lặp")
      continue
    seen.add(qid)
    original = by_id[qid]
    for name in ("q_num", "stem", "options", "raw_key", "hint_group", "student_note"):
      if name not in row:
        errors.append(f"{qid}, {name}: thiếu field bắt buộc")
    q_num = row.get("q_num")
    if not isinstance(q_num, str) or not q_num.isdigit() or int(q_num) < 1:
      errors.append(f"{qid}, q_num: phải là chuỗi số nguyên từ 1 trở lên")
    stem = row.get("stem")
    if not isinstance(stem, str) or not stem.strip():
      errors.append(f"{qid}, stem: không được để trống")
    options = row.get("options")
    if not isinstance(options, list) or (not options and not original.has_image):
      errors.append(f"{qid}, options: phải là danh sách không rỗng")
    elif len(options) > 4:
      errors.append(f"{qid}, options: tối đa 4 phương án A-D")
    elif isinstance(options, list):
      for opt_index, option in enumerate(options):
        expected = chr(ord("A") + opt_index)
        if not isinstance(option, str) or not re.match(rf"^{expected}\.\s+\S", option):
          errors.append(f"{qid}, options[{opt_index}]: phải bắt đầu bằng '{expected}. ' và có nội dung")
    raw_key = row.get("raw_key")
    if raw_key is not None and (not isinstance(raw_key, str) or raw_key not in {"A", "B", "C", "D"}):
      errors.append(f"{qid}, raw_key: phải là A-D hoặc null (nhận {raw_key!r})")
    hint_group = row.get("hint_group")
    if hint_group is not None and (type(hint_group) is not int or hint_group not in range(1, 7)):
      errors.append(f"{qid}, hint_group: phải là số nguyên 1-6 hoặc null")
    if not isinstance(row.get("student_note"), str):
      errors.append(f"{qid}, student_note: phải là chuỗi")
  if check_missing:
    for q in questions:
      if q.id not in seen:
        errors.append(f"{q.id}, id: thiếu câu hỏi trong questions")
  return errors


def _manual_payload_errors(payload: Any) -> list[str]:
  if not isinstance(payload, dict):
    return ["tệp: nội dung gốc phải là object JSON"]
  errors: list[str] = []
  if not isinstance(payload.get("_huong_dan"), dict):
    errors.append("_huong_dan: phải là object hướng dẫn mới")
  if not isinstance(payload.get("meta"), dict):
    errors.append("meta: phải là object")
  else:
    meta = payload["meta"]
    for name in ("created_at", "last_updated_at", "source_hash", "model_used"):
      if not isinstance(meta.get(name), str):
        errors.append(f"meta.{name}: phải là chuỗi")
    if type(meta.get("question_count")) is not int or meta["question_count"] < 0:
      errors.append("meta.question_count: phải là số nguyên không âm")
    elif isinstance(payload.get("questions"), list) and meta["question_count"] != len(payload["questions"]):
      errors.append("meta.question_count: không khớp số phần tử trong questions")
  if not isinstance(payload.get("fingerprint"), str) or not payload["fingerprint"]:
    errors.append("fingerprint: phải là chuỗi không rỗng")
  if not isinstance(payload.get("questions"), list):
    errors.append("questions: phải là danh sách")
    return errors
  if not payload["questions"]:
    errors.append("questions: danh sách không được rỗng")
  internal = payload.get("_internal", {})
  if not isinstance(internal, dict):
    errors.append("_internal: phải là object; xoá field lỗi hoặc tạo lại file")
    internal = {}
  if "_internal" not in payload:
    errors.append("_internal: thiếu; các câu sẽ dùng metadata mặc định")
  seen: set[str] = set()
  for index, row in enumerate(payload["questions"], start=1):
    if not isinstance(row, dict):
      errors.append(f"mục {index}: phải là object JSON")
      continue
    qid = row.get("id")
    if not isinstance(qid, str) or not qid:
      errors.append(f"mục {index}, id: phải là chuỗi không rỗng")
      continue
    if qid in seen:
      errors.append(f"{qid}, id: bị lặp")
    seen.add(qid)
    item_internal = internal.get(qid, {})
    if qid in internal and not isinstance(item_internal, dict):
      errors.append(f"{qid}, _internal: phải là object")
    elif isinstance(item_internal, dict):
      for name, value in item_internal.items():
        if name not in _INTERNAL_DEFAULTS:
          continue
        if name in {"has_image", "page_has_img", "image_error"}:
          valid = type(value) is bool
        elif name == "image_path":
          valid = value is None or isinstance(value, str)
        elif name == "bucket":
          valid = isinstance(value, str) and bool(value.strip())
        else:
          valid = type(value) is int and value >= 0
        if not valid:
          errors.append(f"{qid}, _internal.{name}: giá trị không hợp lệ ({value!r})")
  rows = payload["questions"]
  valid_rows = [row for row in rows if isinstance(row, dict) and isinstance(row.get("id"), str)]
  for row in valid_rows:
    qid = row["id"]
    item_internal = internal.get(qid) if isinstance(internal.get(qid), dict) else {}
    has_image = item_internal.get("has_image", False) is True
    errors.extend(_manual_rows_errors(
        [replace(_manual_base(row, item_internal), has_image=has_image)], [row],
        check_missing=False))
  return errors


def _manual_base(row: dict[str, Any], internal: dict[str, Any]) -> QuestionItem:
  values = dict(_INTERNAL_DEFAULTS)
  for key, value in internal.items():
    if key in values:
      values[key] = value
  return QuestionItem(
      id=str(row.get("id", "")),
      q_num=row.get("q_num") if isinstance(row.get("q_num"), str) else "",
      stem=row.get("stem") if isinstance(row.get("stem"), str) else "",
      options=row.get("options") if isinstance(row.get("options"), list) else [],
      raw_key=row.get("raw_key"),
      hint_group=row.get("hint_group"),
      student_note=row.get("student_note") if isinstance(row.get("student_note"), str) else "",
      **values,
  )


def _manual_payload_questions(payload: dict[str, Any]) -> list[QuestionItem]:
  internal = payload.get("_internal")
  internal = internal if isinstance(internal, dict) else {}
  result: list[QuestionItem] = []
  for row in payload["questions"]:
    qid = row["id"]
    saved = internal.get(qid)
    if not isinstance(saved, dict):
      ui.console.print(f"[yellow]Cảnh báo:[/] {qid}, _internal: thiếu metadata; dùng giá trị mặc định.")
      saved = {}
    values = dict(_INTERNAL_DEFAULTS)
    for key, value in saved.items():
      if key in values:
        values[key] = value
    for name, default in _INTERNAL_DEFAULTS.items():
      if name not in saved:
        ui.console.print(f"[yellow]Cảnh báo:[/] {qid}, _internal.{name} thiếu; dùng {default!r}.")
    result.append(QuestionItem(
        id=row["id"], q_num=row["q_num"], stem=row["stem"], options=row["options"],
        raw_key=row["raw_key"], hint_group=row["hint_group"], student_note=row["student_note"],
        **values, reviewed=True,
    ))
  return result


def _read_manual_payload(path: Path) -> dict[str, Any]:
  try:
    payload = json.loads(path.read_text(encoding="utf-8"))
  except (OSError, json.JSONDecodeError) as exc:
    raise ValueError([f"tệp: không đọc được JSON ({exc})"]) from exc
  errors = _manual_payload_errors(payload)
  # Missing internal fields are recoverable, and intentionally use safe defaults.
  errors = [error for error in errors if not error.endswith("_internal: thiếu; các câu sẽ dùng metadata mặc định")]
  if errors:
    raise ValueError(errors)
  return payload


def _print_manual_errors(errors: list[str], *, invalid_old: bool = False) -> None:
  title = "File manual_review.json cũ bị lỗi" if invalid_old else "Cần sửa manual_review.json"
  shown = errors[:10]
  lines = ["Không thể dùng lại file:"]
  lines.extend(f"  • {error}" for error in shown)
  if len(errors) > 10:
    lines.append(f"  … và {len(errors) - 10} lỗi khác")
  lines.append("")
  lines.append("Cần tạo mới hoặc sửa các trường được nêu để tiếp tục.")
  ui.console.print(Panel(Text("\n".join(lines)), title=title, border_style="red"))


def _manual_overview(path: Path, payload: dict[str, Any]) -> None:
  meta = payload.get("meta", {})
  timestamp = meta.get("last_updated_at") or meta.get("created_at") or ""
  try:
    parsed = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
    display_time = parsed.astimezone().strftime("%d/%m/%y %H:%M")
  except (ValueError, AttributeError):
    display_time = "không rõ"
  lines = [
      f"File cũ tồn tại:\n  {path}",
      f"Sửa lần cuối: {display_time}",
      f"Số câu: {meta.get('question_count', len(payload.get('questions', [])))}",
      "",
      "manual_review.json chứa câu hỏi đã trích xuất và kiểm tra thủ công.",
      "Có thể dùng lại để bỏ qua OCR (nhận dạng chữ từ ảnh) và AI review (rà soát tự động).",
  ]
  ui.console.print(Panel(Text("\n".join(lines)), title="Kiểm tra thủ công", border_style="cyan"))


def _manual_questionary_confirm(message: str, default: bool = True) -> bool:
  answer = questionary.confirm(message, default=default).ask()
  if answer is None:
    raise ValueError("Đã huỷ thao tác kiểm tra thủ công.")
  return bool(answer)


def _backup_manual_file(path: Path) -> Path:
  timestamp = datetime.now().strftime("%Y%m%dT%H%M%S")
  backup = path.with_name(f"manual_review.before.{timestamp}.json")
  suffix = 1
  while backup.exists():
    backup = path.with_name(f"manual_review.before.{timestamp}-{suffix:02d}.json")
    suffix += 1
  os.replace(path, backup)
  ui.console.print(f"backup: {backup}")
  return backup


def _reuse_manual_file(path: Path) -> list[QuestionItem]:
  payload = _read_manual_payload(path)
  questions = _manual_payload_questions(payload)
  mark_duplicate_options(questions)
  ui.console.print(f"Đã dùng lại {len(questions)} câu hỏi từ {path}. Bỏ qua OCR và AI review.")
  return questions


def _apply_manual_rows(questions: list[QuestionItem],
                       rows: list[dict[str, Any]],
                       internal: dict[str, Any] | None = None) -> list[QuestionItem]:
  internal = internal or {}
  by_id = {q.id: q for q in questions}
  errors = _manual_rows_errors(questions, rows)
  if errors:
    raise ValueError("; ".join(errors))
  edited: dict[str, QuestionItem] = {}
  for row in rows:
    qid = row.get("id")
    original = by_id[qid]
    stem = row.get("stem")
    options = row.get("options")
    raw_key = row.get("raw_key")
    hint_group = row.get("hint_group")
    student_note = row.get("student_note")
    q_num = row.get("q_num")
    saved_internal = internal.get(qid)
    updates = ({name: value for name, value in saved_internal.items()
                if name in _INTERNAL_DEFAULTS}
               if isinstance(saved_internal, dict) else {})
    edited[qid] = replace(
        original, q_num=_normalize_nfc(q_num).strip(),
        stem=_normalize_nfc(stem).strip(),
        options=[_normalize_nfc(option).strip() for option in options], raw_key=raw_key,
        student_note=_normalize_nfc(student_note), hint_group=hint_group,
        colored_fragments=[], colored_opt_idx=[], reviewed=True, **updates)
  return [edited[q.id] for q in questions]


def open_manual_review(file_path: str | Path) -> bool:
  path = Path(file_path)
  ui.console.rule("Kiểm tra thủ công")
  ui.console.print(f"Mở {path.name} để sửa nội dung câu hỏi đã trích xuất từ PDF.")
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
  ui.console.print(f"Không mở được editor tự động. Đường dẫn: {relative_path}")
  return False


def _open_editor(path: Path) -> None:
  open_manual_review(path)
  if questionary.text("Lưu file trong editor rồi nhấn Enter để tiếp tục.").ask() is None:
    raise ValueError("Đã huỷ thao tác kiểm tra thủ công.")


def manual_review_questions(questions: list[QuestionItem], pdf_path: str | Path, *,
                            source_hash: str | None = None, enabled: bool = True,
                            force: bool = False, model_used: str = DEFAULT_REVIEW_MODEL,
                            raw_result_written: bool = False) -> list[QuestionItem]:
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
      payload = _read_manual_payload(cache_path)
      if payload.get("fingerprint") == fingerprint:
        edited = _apply_manual_rows(questions, payload["questions"], payload.get("_internal"))
        mark_duplicate_options(edited)
        ui.console.print(f"Đã dùng lại bản kiểm tra thủ công: {cache_path}")
        return edited
    except (OSError, ValueError, TypeError) as exc:
      details = exc.args[0] if exc.args and isinstance(exc.args[0], list) else [str(exc)]
      _print_manual_errors(details, invalid_old=True)
  if not enabled:
    log_diagnostic(common.make_file_key(cache_path), "preprocess",
                   event="manual_review_skipped", path=str(cache_path))
    return questions
  _print_manual_intro()
  if not raw_result_written:
    _write_raw_result(cache_path.with_name(_RAW_RESULT_FILE), questions, source_hash, model_used)
  created_at = _utc_now()
  _write_manual_file(cache_path, fingerprint, questions, source_hash=source_hash,
                     model_used=model_used, created_at=created_at)
  for attempt in range(3):
    _open_editor(cache_path)
    if not cache_path.is_file():
      ui.console.print("[yellow]File manual_review.json đã bị xoá; tạo lại file ban đầu.[/]")
      _write_manual_file(cache_path, fingerprint, questions, source_hash=source_hash,
                         model_used=model_used, created_at=created_at)
      continue
    try:
      payload = _read_manual_payload(cache_path)
      edited = _apply_manual_rows(questions, payload["questions"], payload.get("_internal"))
    except (OSError, ValueError, TypeError) as exc:
      details = (exc.args[0] if isinstance(exc, ValueError) and exc.args
                 and isinstance(exc.args[0], list)
                 else exc.args[0].split("; ") if isinstance(exc, ValueError) and exc.args
                 else [str(exc)])
      _print_manual_errors(details)
      if attempt + 1 >= 3:
        raise ValueError(
            f"manual_review.json không hợp lệ sau 3 lần thử: {cache_path}") from exc
      if questionary.text("Sửa các lỗi được liệt kê, lưu file rồi nhấn Enter để thử lại.").ask() is None:
        raise ValueError("Đã huỷ thao tác kiểm tra thủ công.") from exc
      continue
    mark_duplicate_options(edited)
    _write_manual_file(cache_path, fingerprint, edited, source_hash=source_hash,
                       model_used=model_used, created_at=created_at)
    ui.console.print(f"Đã lưu các chỉnh sửa: {cache_path}")
    return edited
  raise ValueError(f"manual_review.json không hợp lệ sau 3 lần thử: {cache_path}")


def _render_final_question_images(questions: list[QuestionItem], doc: fitz.Document | None,
                                  img_out_dir: Path, file_key: str) -> None:
  for q in questions:
    if not q.has_image:
      if q.image_path:
        print(f"[Cảnh báo] {q.id}: has_image=false; giữ nguyên ảnh cũ, không tự xoá.")
        log_diagnostic(file_key, "preprocess", event="stale_image_retained",
                       question_id=q.id, image_path=q.image_path,
                       action="giữ file ảnh cũ, đặt image_path=null")
      q.image_path = None
      q.image_error = False
      continue
    try:
      if doc is None:
        raise PDFError("Không mở được PDF để tạo ảnh trang.")
      if q.page_idx < 0 or q.page_idx >= len(doc):
        raise IndexError(f"page_idx={q.page_idx} ngoài phạm vi PDF có {len(doc)} trang")
      path = Path(save_page_snapshot(doc, q.page_idx, img_out_dir, q.id, file_key))
      q.image_path = path.resolve().relative_to(common.ROOT_DIR.resolve()).as_posix()
      q.image_error = False
    except (IndexError, OSError, PDFError, RuntimeError, ValueError) as exc:
      q.image_path = None
      q.image_error = True
      print(f"[ERROR] {q.id}: không tạo được ảnh trang PDF: {exc}")
      log_diagnostic(file_key, "preprocess", event="image_snapshot_error",
                     question_id=q.id, page_idx=q.page_idx, code="IMAGE_SNAPSHOT_ERROR",
                     reason=str(exc), severity="ERROR",
                     action="đặt image_path=null và bỏ qua giải tự động")


def _persist_manual_image_metadata(pdf_path: Path, questions: list[QuestionItem]) -> None:
  path = _manual_cache_path(pdf_path)
  if not path.is_file():
    return
  try:
    payload = _read_manual_payload(path)
  except (OSError, ValueError) as exc:
    print(f"[Cảnh báo] Không cập nhật được metadata ảnh trong manual_review.json: {exc}")
    return
  internal = payload.get("_internal")
  if not isinstance(internal, dict):
    raise ValueError("manual_review.json có _internal không hợp lệ; không thể lưu image_path.")
  for q in questions:
    item = internal.get(q.id)
    if not isinstance(item, dict):
      continue
    item.update(
        has_image=q.has_image, image_path=q.image_path, image_error=q.image_error,
        page_idx=q.page_idx, start_page_idx=q.start_page_idx, end_page_idx=q.end_page_idx,
        page_has_img=q.page_has_img, bucket=q.bucket)
  write_json(path, payload, reason="cập nhật đường dẫn ảnh sau kiểm tra thủ công")


def _print_manual_intro() -> None:
  ui.console.print(Panel(Text(
      "manual_review.json là file chứa danh sách câu hỏi đã trích xuất từ PDF.\n"
      "Bạn có thể mở file bằng Zed, VS Code hoặc editor khác để:\n"
      "  • Sửa lỗi OCR (chữ dính, số sai, phương án trùng, ...)\n"
      "  • Điền raw_key (đáp án) nếu đề có công bố\n"
      "  • Gán hint_group (nhóm gợi ý) nếu đề phân nhóm\n"
      "  • Kiểm tra has_image trong _internal và sửa theo PDF gốc\n"
      "Sau khi sửa, lưu file và quay lại terminal để pipeline tiếp tục.\n"
      "File này sẽ được tái sử dụng ở các lần chạy sau."),
      title="Kiểm tra thủ công (manual review)", border_style="cyan"))


def _load_existing_manual(pdf_path: Path, *, enabled: bool, force: bool) -> list[QuestionItem] | None:
  path = _manual_cache_path(pdf_path)
  if not path.is_file():
    return None
  interactive = enabled
  try:
    payload = _read_manual_payload(path)
  except ValueError as exc:
    details = exc.args[0] if exc.args and isinstance(exc.args[0], list) else [str(exc)]
    _print_manual_errors(details, invalid_old=True)
    if interactive:
      if not _manual_questionary_confirm("File cũ bị lỗi. Tạo mới lại?", default=True):
        raise ValueError("Người dùng huỷ vì file cũ lỗi") from exc
    else:
      ui.console.print("Cảnh báo: file lỗi được giữ nguyên; pipeline chạy tiếp nhưng không ghi đè file này.")
    return None
  if interactive:
    _manual_overview(path, payload)
    if not force and _manual_questionary_confirm("Dùng lại manual_review.json cũ?", default=True):
      return _reuse_manual_file(path)
    _backup_manual_file(path)
    return None
  if not force:
    return _reuse_manual_file(path)
  return None


def preprocess_pdf(pdf_path: str | Path, *, ai_review: bool = True, force: bool = False,
                   ocr_done: bool = False, allow_ocr: bool = True,
                   review_model: str | None = None, review_fallback_model: str | None = None,
                   metrics: dict | None = None, manual_review: bool = False) -> list[QuestionItem]:
  pdf_path = Path(pdf_path)
  existing = _load_existing_manual(pdf_path, enabled=manual_review, force=force)
  if existing is not None:
    questions = existing
    source = pdf_path
  else:
    source = Path(pdf_path) if ocr_done or not allow_ocr else ensure_ocr(pdf_path)
    source_hash = _pdf_digest(source)
    with open_pdf(source) as doc:
      questions = parse_questions(_extract_clean_lines(doc), doc=doc,
                                  img_out_dir=DEFAULT_IMG_DIR / common.make_file_key(pdf_path))
      if questions and ai_review:
        questions = review_questions_with_ai(questions, doc, source, force=force, source_hash=source_hash,
                                             model=review_model, fallback=review_fallback_model,
                                             metrics=metrics, file_key=common.make_file_key(pdf_path))
      mark_duplicate_options(questions)
    if questions and manual_review:
      model = review_model or (DEFAULT_REVIEW_MODEL if ai_review else "không chạy AI")
      cache_path = _manual_cache_path(pdf_path)
      fingerprint = _manual_fingerprint(questions, source_hash)
      _write_raw_result(cache_path.with_name(_RAW_RESULT_FILE), questions, source_hash, model)
      ui.console.rule("Kiểm tra thủ công")
      ui.console.print(f"Đã tạo file câu hỏi và snapshot để so sánh trong {cache_path.parent}:")
      ui.console.print("  manual_review.json: file cần xem và có thể chỉnh sửa")
      ui.console.print("  raw_result.json: snapshot kết quả ban đầu, chỉ dùng để so sánh")
      ui.console.print("Mẹo: mở cả hai file trong Zed để đối chiếu.")
      questions = manual_review_questions(
          questions, source, source_hash=source_hash, enabled=True, force=True,
          model_used=model, raw_result_written=True)

  file_key = common.make_file_key(pdf_path)
  image_dir = DEFAULT_IMG_DIR / file_key
  if any(q.has_image for q in questions):
    try:
      with open_pdf(source) as doc:
        _render_final_question_images(questions, doc, image_dir, file_key)
    except (OSError, PDFError, RuntimeError, ValueError) as exc:
      print(f"[ERROR] Không mở được PDF để tạo ảnh: {exc}")
      _render_final_question_images(questions, None, image_dir, file_key)
  else:
    _render_final_question_images(questions, None, image_dir, file_key)
  _persist_manual_image_metadata(pdf_path, questions)
  return questions



