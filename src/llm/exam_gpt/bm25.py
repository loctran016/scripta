"""Chấm điểm BM25 cục bộ cho bước thu thập dữ liệu truy xuất.

Module thuần: tách âm tiết tiếng Việt, bỏ dấu, và tính BM25. Không gọi API,
không phụ thuộc lớp truy xuất. IDF lấy từ chính các sách Markdown đã chọn
(đọc toàn văn, cắt cửa sổ ~1500 ký tự) và lưu cache theo danh sách sha256 sách.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from src.core import common
from .storage import write_json

TOKENIZER_VERSION = "vi-syl-uni-bi-v1"
BM25_VERSION = 1
K1 = 1.5
B = 0.75
WINDOW_CHARS = 1500
WINDOW_STEP = 1200
BIGRAM_MIN_DF = 2

STOPWORDS = frozenset(
    "là và của có được các những một trong cho với này khi để ở không bị từ theo như "
    "đã sẽ ra vào lên nào gì sau đây câu đúng sai nhất".split())

_WORD_RE = re.compile(r"[^\w\s]|_")
_IDF_MEMO: dict[str, tuple["Bm25Index", "Bm25Index"]] = {}
_IDF_MEMO_LIMIT = 4


def _syllables(text: str) -> list[str]:
    """NFC + casefold, thay ký tự không phải chữ/số bằng khoảng trắng rồi tách âm tiết."""
    normalized = unicodedata.normalize("NFC", text).casefold()
    return _WORD_RE.sub(" ", normalized).split()


def tokenize(text: str, *, bigrams: bool = True) -> list[str]:
    """Trả unigram (đã bỏ stopword) và bigram ghép 2 âm tiết liền nhau trong chuỗi gốc."""
    syllables = _syllables(text)
    tokens = [syllable for syllable in syllables if syllable not in STOPWORDS]
    if bigrams:
        tokens.extend(f"{left} {right}" for left, right in zip(syllables, syllables[1:])
                      if left not in STOPWORDS and right not in STOPWORDS)
    return tokens


def fold(text: str) -> str:
    """Bỏ dấu tiếng Việt (đ -> d) để so khớp biến thể không dấu."""
    decomposed = unicodedata.normalize("NFD", unicodedata.normalize("NFC", text).casefold())
    plain = "".join(char for char in decomposed if not unicodedata.combining(char))
    return plain.replace("đ", "d")


@dataclass(frozen=True)
class Bm25Index:
    """Tần suất tài liệu và độ dài trung bình; IDF tính theo df, N, avgdl."""

    df: dict[str, int]
    n_docs: int
    avgdl: float

    @classmethod
    def from_documents(cls, documents: list[list[str]]) -> "Bm25Index":
        df: dict[str, int] = {}
        total = 0
        for tokens in documents:
            total += len(tokens)
            for token in set(tokens):
                df[token] = df.get(token, 0) + 1
        return cls(df, len(documents), total / max(1, len(documents)))

    def idf(self, term: str) -> float:
        df = max(1, self.df.get(term, 0))
        return math.log(1 + (max(self.n_docs, 1) - df + 0.5) / (df + 0.5))

    def score(self, query_tokens: list[str], doc_tokens: list[str], *,
              k1: float = K1, b: float = B) -> float:
        if not query_tokens or not doc_tokens:
            return 0.0
        counts = Counter(doc_tokens)
        norm = k1 * (1 - b + b * len(doc_tokens) / max(self.avgdl, 1e-9))
        total = 0.0
        for term in dict.fromkeys(query_tokens):
            tf = counts.get(term, 0)
            if tf:
                total += self.idf(term) * tf * (k1 + 1) / (tf + norm)
        return total


def score_matrix(queries: list[list[str]], documents: list[list[str]],
                 index: Bm25Index) -> tuple[list[list[float]], list[list[int]]]:
    """Điểm (làm tròn 6 chữ số) và số token không trùng của câu xuất hiện trong đoạn."""
    doc_sets = [set(document) for document in documents]
    scores, shared = [], []
    for query in queries:
        query_set = set(query)
        scores.append([round(index.score(query, document), 6) for document in documents])
        shared.append([len(query_set & doc_set) for doc_set in doc_sets])
    return scores, shared


def pool_index(texts: list[str], *, folded: bool = False) -> Bm25Index:
    """IDF dự phòng tính trên chính các đoạn của lát khi thiếu file sách."""
    if folded:
        return Bm25Index.from_documents([tokenize(fold(text), bigrams=False) for text in texts])
    return Bm25Index.from_documents([tokenize(text) for text in texts])


def _windows(text: str) -> list[str]:
    if not text:
        return []
    return [text[start:start + WINDOW_CHARS]
            for start in range(0, len(text), WINDOW_STEP) if text[start:start + WINDOW_CHARS]]


def _idf_dir() -> Path:
    return common.ROOT_DIR / ".cache" / "exam_gpt" / "bm25_idf"


def book_identity(books: list) -> str:
    """SHA-256 của danh sách sha256 sách đã sort + phiên bản tokenizer."""
    digests = sorted(str(book.sha256) for book in books)
    return hashlib.sha256("|".join([TOKENIZER_VERSION, *digests]).encode("utf-8")).hexdigest()


def _index_from(df: Any, n_docs: Any, avgdl: Any) -> Bm25Index | None:
    if not isinstance(df, dict) or not df or not isinstance(n_docs, int):
        return None
    try:
        return Bm25Index({str(term): int(count) for term, count in df.items()},
                         n_docs, float(avgdl))
    except (TypeError, ValueError):
        return None


def _load_indexes(path: Path) -> tuple[Bm25Index | None, Bm25Index | None]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return None, None
    if not isinstance(data, dict) or data.get("version") != TOKENIZER_VERSION:
        return None, None
    index = _index_from(data.get("df"), data.get("n_docs"), data.get("avgdl"))
    fold_data = data.get("fold")
    folded = (_index_from(fold_data.get("df"), fold_data.get("n_docs"), fold_data.get("avgdl"))
              if isinstance(fold_data, dict) else None)
    return index, folded


def _df_payload(index: Bm25Index) -> dict[str, int]:
    return {term: count for term, count in index.df.items()
            if " " not in term or count >= BIGRAM_MIN_DF}


def _store_indexes(path: Path, index: Bm25Index, folded: Bm25Index) -> None:
    payload = {"version": TOKENIZER_VERSION, "k1": K1, "b": B,
               "n_docs": index.n_docs, "avgdl": index.avgdl,
               "bigram_min_df": BIGRAM_MIN_DF, "df": _df_payload(index),
               "fold": {"n_docs": folded.n_docs, "avgdl": folded.avgdl,
                        "df": _df_payload(folded)}}
    write_json(path, payload, reason="lưu IDF BM25 dựng từ sách")


def _remember(identity: str, indexes: tuple[Bm25Index, Bm25Index]) -> None:
    _IDF_MEMO[identity] = indexes
    while len(_IDF_MEMO) > _IDF_MEMO_LIMIT:
        _IDF_MEMO.pop(next(iter(_IDF_MEMO)))


def book_indexes(books: list) -> tuple[Bm25Index, Bm25Index]:
    """IDF có dấu và IDF đã bỏ dấu từ toàn văn các sách; dựng một lần rồi đọc lại."""
    identity = book_identity(books)
    memo = _IDF_MEMO.get(identity)
    if memo is not None:
        return memo
    path = _idf_dir() / f"{identity}.json"
    index, folded = _load_indexes(path)
    if index is None or folded is None:
        documents: list[list[str]] = []
        folded_documents: list[list[str]] = []
        for book in books:
            book_path = Path(book.path)
            if not book_path.is_file():
                raise FileNotFoundError(str(book_path))
            text = book_path.read_text(encoding="utf-8")
            for window in _windows(text):
                documents.append(tokenize(window))
                folded_documents.append(tokenize(fold(window), bigrams=False))
        index = Bm25Index.from_documents(documents)
        folded = Bm25Index.from_documents(folded_documents)
        _store_indexes(path, index, folded)
    _remember(identity, (index, folded))
    return index, folded
