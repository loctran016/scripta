import runpy
import sys

import pytest

from src.llm.exam_gpt import __main__ as dispatcher
from src.llm.exam_gpt import cli, config


def test_dispatch_legacy_preserves_other_arguments(monkeypatch):
    calls = []
    monkeypatch.setattr(sys, "argv", ["exam_gpt", "--legacy", "--in", "đề.pdf"])
    monkeypatch.setattr(runpy, "run_module", lambda name, **kwargs: calls.append((name, kwargs, sys.argv[:])))
    dispatcher.main()
    assert calls == [("src.llm.exam_solver", {"run_name": "__main__", "alter_sys": True}, ["exam_gpt", "--in", "đề.pdf"])]


def test_dispatch_defaults_to_new_cli(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["exam_gpt", "--yes"])
    monkeypatch.setattr(cli, "main", lambda: 7)
    with pytest.raises(SystemExit) as exc:
        dispatcher.main()
    assert exc.value.code == 7


def test_settings_reject_nonpositive_batch_size(monkeypatch):
    monkeypatch.setenv("EXAM_GPT_SHORT_PER_REQUEST", "0")
    with pytest.raises(ValueError, match="EXAM_GPT_SHORT_PER_REQUEST"):
        config.load_settings()


def test_dry_classify_disables_ocr(monkeypatch, tmp_path):
    from src.llm.exam_gpt import preprocess
    pdf = tmp_path / "exam.pdf"
    pdf.write_bytes(b"pdf")
    monkeypatch.setattr(cli.common, "resolve_inputs", lambda *args: ([pdf], None))
    monkeypatch.setattr(cli, "load_settings", config.load_settings)
    monkeypatch.setattr("src.llm.exam_gpt.pipeline._scan_inputs", lambda _: [(pdf, tmp_path)])
    received = {}
    monkeypatch.setattr(preprocess, "preprocess_pdf", lambda *args, **kwargs: received.update(kwargs) or [])
    assert cli.main(["--dry-classify", "--in", str(pdf)]) == 0
    assert received == {"ai_review": False, "allow_ocr": False}
