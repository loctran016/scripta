"""Đọc cấu hình cho hệ giải đề mới."""

import os
from dataclasses import dataclass

from src.core import common  # Nạp .env theo cấu hình chung của dự án.
from src.llm.exam_logging import log_print as print

DEFAULT_REVIEW_MODEL = "gemini-3.1-flash-lite"
DEFAULT_REVIEW_FALLBACK_MODEL = "gemini-3.8-flash"
@dataclass(frozen=True)
class Settings:
    model: str
    reasoning_short: str
    reasoning_long: str
    long_stem_words: int
    long_option_words: int
    short_per_request: int
    long_per_request: int
    out_tokens_per_q: int
    long_out_tokens_per_q: int
    reasoning_reserve_short: int
    reasoning_reserve_long: int
    file_search_results: int
    file_search_results_short: int
    short_search_group: int
    long_search_group: int
    chunk_size: int
    chunk_overlap: int
    mode: str
    review_model: str
    review_fallback_model: str
    max_retries: int


def _positive_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    try:
        value = int(str(raw).strip()) if raw is not None and str(raw).strip() else default
    except ValueError:
        raise ValueError(f"{name} phải là số nguyên dương") from None
    if value < 1:
        raise ValueError(f"{name} phải là số nguyên dương")
    return value


def load_settings() -> Settings:
    """Lấy cấu hình hiện tại từ môi trường."""
    top_k_name = "EXAM_GPT_RAG_TOP_K" if os.getenv("EXAM_GPT_RAG_TOP_K") else "EXAM_GPT_FILE_SEARCH_RESULTS"
    return Settings(
        model=os.getenv("OPENAI_SOLVE_MODEL") or os.getenv("EXAM_GPT_MODEL") or "gpt-6-luna",
        reasoning_short=os.getenv("EXAM_GPT_REASONING_SHORT") or "low",
        reasoning_long=os.getenv("EXAM_GPT_REASONING_LONG") or "medium",
        long_stem_words=_positive_int("EXAM_GPT_LONG_STEM_WORDS", 60),
        long_option_words=_positive_int("EXAM_GPT_LONG_OPTION_WORDS", 12),
        short_per_request=_positive_int("EXAM_GPT_SHORT_PER_REQUEST", 15),
        long_per_request=_positive_int("EXAM_GPT_LONG_PER_REQUEST", 10),
        out_tokens_per_q=_positive_int("EXAM_GPT_OUT_TOKENS_PER_Q", 700),
        long_out_tokens_per_q=_positive_int("EXAM_GPT_OUT_TOKENS_PER_Q_LONG", 2000),
        reasoning_reserve_short=_positive_int("EXAM_GPT_REASONING_RESERVE_SHORT", 3000),
        reasoning_reserve_long=_positive_int("EXAM_GPT_REASONING_RESERVE_LONG", 6000),
        file_search_results=_positive_int(top_k_name, 5),
        file_search_results_short=_positive_int("EXAM_GPT_FILE_SEARCH_RESULTS_SHORT", 3),
        short_search_group=_positive_int("EXAM_GPT_SHORT_SEARCH_GROUP", 3),
        long_search_group=_positive_int("EXAM_GPT_LONG_SEARCH_GROUP", 2),
        chunk_size=_positive_int("EXAM_GPT_CHUNK_SIZE", 500),
        chunk_overlap=int(os.getenv("EXAM_GPT_CHUNK_OVERLAP") or 100),
        mode=os.getenv("EXAM_GPT_MODE") or "batch",
        review_model=os.getenv("EXAM_GPT_REVIEW_MODEL") or DEFAULT_REVIEW_MODEL,
        review_fallback_model=os.getenv("EXAM_GPT_REVIEW_FALLBACK_MODEL") or DEFAULT_REVIEW_FALLBACK_MODEL,
        max_retries=_positive_int("EXAM_GPT_MAX_RETRIES", 3),
    )
