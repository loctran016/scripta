from __future__ import annotations

import builtins
import contextvars
import shutil
import sys
import threading
import time
import traceback
import unicodedata
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import TextIO

from src.core import common

_ACTIVE_LOGGER: contextvars.ContextVar["ExamFileLogger | None"] = (
    contextvars.ContextVar("exam_file_logger", default=None)
)
_TERMINAL_LOCK = threading.RLock()
_PATH_LOCKS: dict[str, threading.RLock] = {}
_PATH_LOCKS_LOCK = threading.Lock()
_STATUS_LINES: dict[str, str] = {}
_RENDERED_STATUS_COUNT = 0


def _lock_for(path: Path) -> threading.RLock:
    key = str(path.resolve())
    with _PATH_LOCKS_LOCK:
        return _PATH_LOCKS.setdefault(key, threading.RLock())


def _file_lock(stream: TextIO, acquire: bool) -> None:
    try:
        import fcntl
    except ImportError:
        try:
            import msvcrt
        except ImportError:
            return
        stream.seek(0)
        mode = msvcrt.LK_LOCK if acquire else msvcrt.LK_UNLCK
        msvcrt.locking(stream.fileno(), mode, 1)
    else:
        mode = fcntl.LOCK_EX if acquire else fcntl.LOCK_UN
        fcntl.flock(stream.fileno(), mode)


@contextmanager
def cache_write_lock(path: Path):
    lock_path = path.with_name(f".{path.name}.lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with _lock_for(path), lock_path.open("a+b") as stream:
        _file_lock(stream, True)
        try:
            yield
        finally:
            _file_lock(stream, False)


def _draw_statuses() -> None:
    global _RENDERED_STATUS_COUNT
    if not sys.stdout.isatty():
        return
    lines = list(_STATUS_LINES.values())
    if _RENDERED_STATUS_COUNT:
        sys.stdout.write(f"\033[{_RENDERED_STATUS_COUNT}A")
    for line in lines:
        sys.stdout.write(f"\r\033[2K{line}\n")
    for _ in range(_RENDERED_STATUS_COUNT - len(lines)):
        sys.stdout.write("\r\033[2K\n")
    _RENDERED_STATUS_COUNT = len(lines)
    sys.stdout.flush()


def _terminal_width(text: str) -> int:
    width = 0
    for char in text:
        if unicodedata.category(char).startswith("M"):
            continue
        width += 2 if unicodedata.east_asian_width(char) in {"F", "W"} else 1
    return width


def _truncate_status(status: str, width: int) -> str:
    if _terminal_width(status) <= width:
        return status
    if width <= 0:
        return ""
    result = []
    used = 0
    for char in status:
        char_width = (
            0
            if unicodedata.category(char).startswith("M")
            else 2 if unicodedata.east_asian_width(char) in {"F", "W"} else 1
        )
        if used + char_width > width - 1:
            break
        result.append(char)
        used += char_width
    return "".join(result) + "…"


def _update_status(key: str, display: str, message: str) -> None:
    text = " ".join(message.split())
    if not text:
        return
    width = max(1, shutil.get_terminal_size((100, 20)).columns - 1)
    status = _truncate_status(f"[{display}] {text}", width)
    with _TERMINAL_LOCK:
        previous = _STATUS_LINES.get(key)
        if not sys.stdout.isatty() and previous == status:
            return
        _STATUS_LINES[key] = status
        if sys.stdout.isatty():
            _draw_statuses()
        else:
            sys.stdout.write(f"{status}\n")
            sys.stdout.flush()


def _print_block(logger: ExamFileLogger, block: str) -> None:
    global _RENDERED_STATUS_COUNT
    with _TERMINAL_LOCK:
        _STATUS_LINES.pop(logger.lock_key, None)
        if sys.stdout.isatty() and _RENDERED_STATUS_COUNT:
            sys.stdout.write(f"\033[{_RENDERED_STATUS_COUNT}A")
            for _ in range(_RENDERED_STATUS_COUNT):
                sys.stdout.write("\r\033[2K\n")
            _RENDERED_STATUS_COUNT = 0
        elif not sys.stdout.isatty():
            sys.stdout.write("\n")
        sys.stdout.write(block)
        if not block.endswith("\n"):
            sys.stdout.write("\n")
        sys.stdout.flush()
        _draw_statuses()


class ExamFileLogger:
    def __init__(self, source_path: str | Path) -> None:
        self.source_path = Path(source_path).resolve()
        self.file_key = common.make_file_key(self.source_path)
        self.display_name = self._display_path(self.source_path)
        self.log_path = common.ROOT_DIR / "logs" / f"{self.file_key}.log"
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.lock_key = str(self.log_path.resolve())
        self._lock = _lock_for(self.log_path)
        self._started = time.monotonic()
        self._lines: list[str] = []
        self._finished = False
        self._stream = self.log_path.open("a", encoding="utf-8", buffering=1)
        self._write(
            f"\n===== RUN {datetime.now().astimezone().isoformat(timespec='seconds')} "
            f"| {self.source_path} =====\n"
        )
        self.status("đang bắt đầu")

    @staticmethod
    def _display_path(path: Path) -> str:
        parent = path.parent.name
        return f"{parent}/{path.name}" if parent else path.name

    def _write(self, text: str) -> None:
        with self._lock:
            _file_lock(self._stream, True)
            try:
                self._stream.write(text)
                self._stream.flush()
                self._lines.append(text)
            finally:
                _file_lock(self._stream, False)

    def write(self, text: str, *, update_status: bool = True) -> None:
        if self._finished:
            return
        self._write(text)
        if update_status:
            message = text.rstrip("\r\n").splitlines()
            if message:
                _update_status(self.lock_key, self.display_name, message[-1])

    def status(self, message: str) -> None:
        _update_status(self.lock_key, self.display_name, message)

    def exception(self, error: Exception) -> None:
        self.write(f"❌ {type(error).__name__}: {error}\n")
        self.write(traceback.format_exc(), update_status=False)

    def finish(self, success: bool, error: Exception | None = None, waiting: bool = False) -> None:
        if self._finished:
            return
        if error is not None:
            self.exception(error)
        duration = time.monotonic() - self._started
        outcome = ("CHƯA XONG — đang chờ batch" if waiting
                   else "thành công" if success else "thất bại")
        summary = (
            f"Tổng kết: {outcome} | Thời gian: {duration:.1f}s | "
            f"Log: {self.log_path}\n"
        )
        self._write(summary)
        self._finished = True
        self._stream.close()
        block = (
            f"===== {self.display_name} =====\n"
            + "".join(self._lines)
        )
        _print_block(self, block)


def current_logger() -> ExamFileLogger | None:
    return _ACTIVE_LOGGER.get()


def activate_logger(logger: ExamFileLogger):
    return _ACTIVE_LOGGER.set(logger)


def restore_logger(token: contextvars.Token) -> None:
    _ACTIVE_LOGGER.reset(token)


def log_print(*args, **kwargs) -> None:
    logger = current_logger()
    target = kwargs.get("file")
    if logger is None or (target is not None and target not in {sys.stdout, sys.stderr}):
        builtins.print(*args, **kwargs)
        return
    sep = kwargs.get("sep", " ")
    end = kwargs.get("end", "\n")
    logger.write(sep.join(str(arg) for arg in args) + end)


def log_cache_event(message: str) -> None:
    log_print(f"[Cache] {message}", flush=True)


def terminal_prompt(text: str) -> None:
    with _TERMINAL_LOCK:
        stream = sys.__stdout__ or sys.stdout
        stream.write(text)
        stream.flush()


def log_prompt(text: str) -> None:
    logger = current_logger()
    if logger is None:
        builtins.print(text, end="", flush=True)
        return
    logger.write(text, update_status=False)
    terminal_prompt(text)

