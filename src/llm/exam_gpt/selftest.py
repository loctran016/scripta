"""Kiểm tra thủ công Responses + File Search và Batch bằng dữ liệu mẫu."""

import json
import tempfile
import time
from pathlib import Path
from typing import Any

from openai import OpenAI
from src.core.prompts import render_prompt
from src.llm.exam_logging import log_print as print
from .books import _field, _verify_ready
from .config import Settings
from .solve import _response_text

_BOOK = "# Tim\nTim bơm máu đi khắp cơ thể.\n\n# Phổi\nPhổi trao đổi oxy và carbon dioxide.\n\n# Thận\nThận lọc máu và tạo nước tiểu.\n"
_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["answer", "quote"],
           "properties": {"answer": {"type": "string"}, "quote": {"type": "string"}}}


def _body(model: str, store_id: str) -> dict:
    return {"model": model, "reasoning": {"effort": "low"},
            "input": [{"role": "developer", "content": [{"type": "input_text", "text": render_prompt("exam_gpt_selftest")}]},
                      {"role": "user", "content": [{"type": "input_text", "text": "Tim có chức năng gì?"}]}],
            "tools": [{"type": "file_search", "vector_store_ids": [store_id]}],
            "tool_choice": "required", "max_output_tokens": 700,
            "text": {"format": {"type": "json_schema", "name": "selftest", "strict": True, "schema": _SCHEMA}}}


def _check(response: Any) -> tuple[bool, bool, dict]:
    called = any(_field(item, "type") == "file_search_call" for item in (_field(response, "output", []) or []))
    try:
        value = json.loads(_response_text(response))
        valid = (isinstance(value, dict) and set(value) == {"answer", "quote"}
                 and all(isinstance(value[k], str) for k in value)
                 and bool(value["quote"]) and value["quote"] in _BOOK
                 and _field(response, "status") == "completed")
    except (ValueError, TypeError, KeyError):
        valid = False
    usage = _field(response, "usage", {}) or {}
    tokens = {"input": _field(usage, "input_tokens", 0), "output": _field(usage, "output_tokens", 0)}
    return called, valid, tokens


def run_selftest(settings: Settings, *, client: Any = None, max_wait_seconds: float = 900.0) -> int:
    """Tạo tài nguyên tạm, gọi API thật theo yêu cầu --selftest rồi dọn dẹp."""
    if client is None:
        try:
            client = OpenAI(timeout=180.0, max_retries=2)
        except Exception as exc:
            print(f"Không khởi tạo được OpenAI: {type(exc).__name__}")
            return 1
    store_id = book_file_id = input_file_id = batch_id = None
    output_ids: list[str] = []
    batch_terminal = False
    result_code = 1
    try:
        with tempfile.TemporaryDirectory(prefix="exam-gpt-selftest-") as folder:
            book = Path(folder) / "sach-mau.md"
            book.write_text(_BOOK, encoding="utf-8")
            store_id = _field(client.vector_stores.create(name="docmint-selftest-temp"), "id")
            if not store_id:
                raise ValueError("Không tạo được store thử nghiệm")
            with book.open("rb") as stream:
                uploaded = client.vector_stores.files.upload_and_poll(
                    vector_store_id=store_id, file=stream,
                    chunking_strategy={"type": "static", "static": {"max_chunk_size_tokens": 500, "chunk_overlap_tokens": 100}},
                    max_wait_seconds=300,
                )
            book_file_id = _field(uploaded, "id")
            if _field(uploaded, "status") != "completed":
                raise ValueError("Sách mẫu chưa lập chỉ mục xong")
            _verify_ready(client, store_id, book_file_id, 500, 100)
            response = client.responses.create(**_body(settings.model, store_id))
            called, valid, tokens = _check(response)
            print(f"Sync: file_search={'có' if called else 'không'}, JSON={'hợp lệ' if valid else 'không hợp lệ'}, token={tokens}")
            lines = [{"custom_id": f"selftest-{i}", "method": "POST", "url": "/v1/responses", "body": _body(settings.model, store_id)} for i in (1, 2)]
            source = Path(folder) / "batch.jsonl"
            source.write_text("".join(json.dumps(line, ensure_ascii=False) + "\n" for line in lines), encoding="utf-8")
            with source.open("rb") as stream:
                input_file_id = _field(client.files.create(file=stream, purpose="batch"), "id")
            submitted = client.batches.create(input_file_id=input_file_id, endpoint="/v1/responses", completion_window="24h", metadata={"run_id": "docmint-selftest"})
            batch_id = _field(submitted, "id")
            deadline = time.monotonic() + max_wait_seconds
            while True:
                status = client.batches.retrieve(batch_id)
                status_name = _field(status, "status")
                print(f"Batch: {status_name}")
                if status_name in {"completed", "failed", "expired", "cancelled"}:
                    batch_terminal = True
                    break
                if time.monotonic() >= deadline:
                    raise TimeoutError("Hết thời gian chờ Batch thử nghiệm")
                time.sleep(min(5.0, max(0.0, deadline - time.monotonic())))
            output_file = _field(status, "output_file_id")
            error_file = _field(status, "error_file_id")
            output_ids = [value for value in (output_file, error_file) if value]
            rows = []
            if output_file:
                content = client.files.content(output_file).text
                rows = [json.loads(line) for line in content.splitlines() if line.strip()]
            checks = []
            for row in rows:
                result = row.get("response") or {}
                checks.append(_check(result.get("body") or {}) if result.get("status_code") == 200 else (False, False, {}))
            ids = [row.get("custom_id") for row in rows]
            batch_ok = status_name == "completed" and sorted(ids) == ["selftest-1", "selftest-2"] and all(a and b for a, b, _ in checks)
            for row, (searched, parsed, row_tokens) in zip(rows, checks):
                print(f"{row.get('custom_id')}: file_search={'có' if searched else 'không'}, JSON={'hợp lệ' if parsed else 'không hợp lệ'}, token={row_tokens}")
            result_code = 0 if called and valid and batch_ok else 1
    except Exception as exc:
        print(f"Selftest thất bại: {type(exc).__name__}")
    finally:
        if batch_id and not batch_terminal:
            try:
                client.batches.cancel(batch_id)
            except Exception:
                print("Không hủy được batch thử nghiệm; hãy kiểm tra trên OpenAI.")
                result_code = 1
        if store_id:
            try:
                client.vector_stores.delete(store_id)
            except Exception:
                print("Không xóa được vector store thử nghiệm; hãy kiểm tra trên OpenAI.")
                result_code = 1
        for file_id in [book_file_id, input_file_id, *output_ids]:
            if file_id:
                try:
                    client.files.delete(file_id)
                except Exception:
                    print("Không xóa được file thử nghiệm; hãy kiểm tra trên OpenAI.")
                    result_code = 1
    return result_code
