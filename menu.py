# /// script
# requires-python = ">=3.10"
# dependencies = ["rich>=15.0.0"]
# ///
"""
Menu tổng hợp cho bộ công cụ NotebookLM. Chạy được trên WSL/Linux, Windows và macOS.

    uv run menu.py          (hoặc: bash menu.sh  /  nhấp đúp menu.cmd trên Windows)

Mọi input/output nằm trong thư mục toolkit (hoặc thư mục đầu ra bạn đặt, ví dụ vault Obsidian).
Mục [5] gọi process_book.py (PDF scan -> Markdown bằng Gemini). Dùng --full để hiện các mục Developing.
"""

import getpass
import json
import os
import platform
import re
import signal
import shutil
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTHONUNBUFFERED", "1")

from src.core import common, ui

HERE = common.TOOLKIT_DIR
os.chdir(HERE)

IS_WIN, IS_MAC, IS_WSL = common.IS_WIN, common.IS_MAC, common.IS_WSL
if IS_WIN:
    os.system("")  # bật mã màu ANSI trong cửa sổ dòng lệnh Windows

# ------------------------------------------------------------------ cài đặt nhớ lại
SETTINGS_FILE = common.TOOLKIT_DIR / ".menu_settings.json"
DEFAULTS = {
    "strip": 0,
    "fm": 0,
    "obs": 0,
    "quiz_mode": "md",
    "quiz_fmt": "markdown",
    "mm_kind": "interactive",
    "book": "Sách giáo khoa",
    "out_root": str(common.KET_QUA_DIR),
    "md_split": 0,
    "md_model": "",
    "md_out": "",
    "md_paid": 0,
    "bt_backend": "api",
    "bt_model": "",
    "bt_thinking": "medium",
    "bt_summary": 1,
}
CHOICES = {
    "quiz_mode": ("md", "quiz", "both"),
    "quiz_fmt": ("markdown", "json", "html"),
    "mm_kind": ("interactive", "note-backed"),
    "bt_backend": ("api", "web"),
    "bt_thinking": ("minimal", "low", "medium", "high"),
}


def load_settings():
    s = dict(DEFAULTS)
    try:
        data = json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
        s.update({k: v for k, v in data.items() if k in DEFAULTS})
    except Exception:  # noqa: BLE001
        pass
    for k in ("strip", "fm", "obs", "md_split", "md_paid", "bt_summary"):
        s[k] = 1 if s[k] in (1, True, "1") else 0
    for k, allowed in CHOICES.items():
        if s[k] not in allowed:
            s[k] = DEFAULTS[k]
    if not str(s["book"]).strip():
        s["book"] = DEFAULTS["book"]
    if not str(s["out_root"]).strip():
        s["out_root"] = DEFAULTS["out_root"]
    if not re.fullmatch(r"[A-Za-z0-9._,-]*", str(s["md_model"])):
        s["md_model"] = ""
    if not re.fullmatch(r"[A-Za-z0-9._,-]*", str(s["bt_model"])):
        s["bt_model"] = ""
    s["md_out"] = str(s["md_out"] or "")
    return s


S = load_settings()


def save_settings():
    SETTINGS_FILE.write_text(
        json.dumps(S, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def cycle(key):
    allowed = CHOICES[key]
    S[key] = allowed[(allowed.index(S[key]) + 1) % len(allowed)]
    save_settings()


def toggle(key):
    S[key] = 1 - S[key]
    save_settings()


# ------------------------------------------------------------------ giao diện (rich)
# Thành phần vẽ nằm ở src/core/ui.py để menu_bien_tap.py, menu_nguon_gv.py dùng chung.
Item, Section = ui.Item, ui.Section
ask, clear, yes = ui.ask, ui.clear, ui.yes

# Giữ lại tên cũ (rỗng) để mã ngoài còn tham chiếu m.RD, m.R... không bị lỗi; có thể xóa.
R = B = ORG = CY = GR = RD = YL = DM = ""


def draw_menu(title, entries):
    """Tương thích cũ: entries dạng 'phím|nhãn', SEP, MID, INFO:, CTR:. Mã mới dùng ui.render_menu()."""
    ui.draw_legacy(title, entries)


def onoff(v):
    return "BẬT" if v else "TẮT"


def yn(v):
    return "có" if v else "chưa"


def short(s, n):
    s = str(s)
    return s if len(s) <= n else "…" + s[-(n - 1) :]


def pause():
    common.wait_for_menu()


# ------------------------------------------------------------------ tiện ích
def find_uv():
    uv = shutil.which("uv")
    if uv:
        return uv
    for cand in (
        Path.home() / ".local" / "bin" / ("uv.exe" if IS_WIN else "uv"),
        Path.home() / ".cargo" / "bin" / ("uv.exe" if IS_WIN else "uv"),
    ):
        if cand.exists():
            return str(cand)
    return None


UV = find_uv()


def get_id():
    try:
        return common.read_notebook_id()
    except SystemExit:
        return ""


def id_short():
    i = get_id()
    return f"{i[:8]}…" if i else "(chưa đặt)"


def count_items(path):
    p = Path(path)
    if not p.is_absolute():
        p = next(
            (
                q
                for q in (common.CONFIG_DIR / p.name, common.ROOT_DIR / p.name)
                if q.exists()
            ),
            common.CONFIG_DIR / p.name,
        )
    if not p.exists():
        return 0
    try:
        return len(common.parse_list_file(p))
    except SystemExit:
        return 0


def pick_list(*files):
    for f in list(files) + common.MASTER_FILES:
        if count_items(f) > 0:
            return f
    return "(chưa có)"


def out_root():
    return Path(S["out_root"])


_ocr_cache = {"ready": None}


def ocr_ready(refresh=False):
    if refresh or _ocr_cache["ready"] is None:
        _ocr_cache["ready"] = bool(common.ocr_ready())
    return _ocr_cache["ready"]


def need_uv():
    if not UV:
        ui.error(
            "Chưa cài uv.",
            "Mở PowerShell chạy:  winget install astral-sh.uv  rồi mở lại menu."
            if IS_WIN
            else "Chạy:  curl -LsSf https://astral.sh/uv/install.sh | sh  rồi mở lại terminal.",
        )
        return False
    return True


def need_id():
    if not get_id():
        ui.error("Chưa có ID notebook.", "Hãy chọn [17] ở menu chính để đặt ID trước.")
        return False
    return True


def show_cmd(cmd):
    return (
        subprocess.list2cmdline(cmd)
        if IS_WIN
        else " ".join(f"'{c}'" if (" " in c or not c) else c for c in cmd)
    )


_POSIX_SUPERVISOR = """
import json, os, signal, subprocess, sys, time

ready_fd = int(sys.argv[1])
gate_fd = int(sys.argv[2])
command = json.loads(sys.argv[3])
group_id = os.getpgrp()
signal.signal(signal.SIGINT, signal.SIG_IGN)
signal.signal(signal.SIGTERM, signal.SIG_IGN)
worker_pid = os.fork()
if worker_pid:
    os.close(ready_fd)
    os.close(gate_fd)
    _, status = os.waitpid(worker_pid, 0)
    if os.WIFEXITED(status):
        os._exit(os.WEXITSTATUS(status))
    os._exit(128 + os.WTERMSIG(status))

interrupted = [False]
signal.signal(signal.SIGINT, lambda *_: interrupted.__setitem__(0, True))
signal.signal(signal.SIGTERM, signal.SIG_DFL)
os.write(ready_fd, b"1")
os.close(ready_fd)
os.read(gate_fd, 1)
os.close(gate_fd)
try:
    child = subprocess.Popen(command) if not interrupted[0] else None
    while child is not None and child.poll() is None and not interrupted[0]:
        try:
            child.wait(timeout=0.1)
        except subprocess.TimeoutExpired:
            pass
    if interrupted[0]:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        os.setpgid(0, 0)
        try:
            os.killpg(group_id, signal.SIGTERM)
        except ProcessLookupError:
            pass
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            try:
                os.killpg(group_id, 0)
            except ProcessLookupError:
                break
            time.sleep(0.05)
        try:
            os.killpg(group_id, signal.SIGKILL)
        except ProcessLookupError:
            pass
        os._exit(130)
    result = child.returncode if child is not None else 0
except FileNotFoundError:
    os.write(2, ("Không tìm thấy lệnh: " + command[0] + "\\n").encode("utf-8"))
    result = 127
except OSError as exc:
    os.write(2, (str(exc) + "\\n").encode())
    result = 127
os._exit(result if result >= 0 else 128 - result)
"""


def _set_foreground(fd, pgid):
    """Change the terminal foreground group while suppressing SIGTTOU."""
    previous = signal.signal(signal.SIGTTOU, signal.SIG_IGN)
    try:
        os.tcsetpgrp(fd, pgid)
    finally:
        signal.signal(signal.SIGTTOU, previous)


def _stop_process_group(proc, pgid):
    """Terminate the launched command and every descendant in its group."""
    try:
        os.killpg(pgid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        try:
            os.killpg(pgid, 0)
        except ProcessLookupError:
            break
        time.sleep(0.05)
    try:
        os.killpg(pgid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    try:
        proc.wait(timeout=2)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


def _command_exists(command, env):
    if os.path.dirname(command):
        path = Path(command)
        if not path.is_absolute():
            path = common.REPO_ROOT / path
        return path.exists()
    return shutil.which(command, path=env.get("PATH")) is not None


def _run_posix(cmd, env):
    """Run in a foreground process group with a signal-aware supervisor."""
    tty_fd = 0
    interactive = False
    original_foreground = None
    if os.isatty(tty_fd):
        try:
            foreground = os.tcgetpgrp(tty_fd)
        except OSError:
            pass
        else:
            if foreground == os.getpgrp():
                interactive = True
                original_foreground = foreground
    if interactive and not _command_exists(cmd[0], env):
        raise FileNotFoundError(cmd[0])
    gate_read = gate_write = ready_read = ready_write = None
    foreground_changed = False
    interrupted = False
    previous_int = None
    proc = None
    try:
        launch_cmd = cmd
        if sys.version_info >= (3, 11):
            popen_options = {"process_group": 0}
        else:
            popen_options = {"preexec_fn": os.setpgrp}
        if interactive:
            gate_read, gate_write = os.pipe()
            ready_read, ready_write = os.pipe()
            launch_cmd = [
                sys.executable,
                "-c",
                _POSIX_SUPERVISOR,
                str(ready_write),
                str(gate_read),
                json.dumps(cmd),
            ]
            popen_options["pass_fds"] = (ready_write, gate_read)
        proc = subprocess.Popen(
            launch_cmd,
            env=env,
            cwd=common.REPO_ROOT,
            **popen_options,
        )
        if gate_read is not None:
            os.close(gate_read)
            gate_read = None
            os.close(ready_write)
            ready_write = None
            ready_signal = os.read(ready_read, 1)
            os.close(ready_read)
            ready_read = None
            if ready_signal != b"1":
                raise RuntimeError("Không khởi động được bộ giám sát tiến trình.")
            _set_foreground(tty_fd, proc.pid)
            foreground_changed = True
            os.write(gate_write, b"1")
            os.close(gate_write)
            gate_write = None
        result = proc.wait()
        if interactive and result in (-signal.SIGKILL, -signal.SIGINT):
            ui.warn("(đã dừng)", lead=True)
            return 130
        return result
    except KeyboardInterrupt:
        interrupted = True
        previous_int = signal.signal(signal.SIGINT, signal.SIG_IGN)
        ui.warn("(đã dừng)", lead=True)
        return 130
    except BrokenPipeError:
        interrupted = True
        previous_int = signal.signal(signal.SIGINT, signal.SIG_IGN)
        ui.warn("(đã dừng)", lead=True)
        return 130
    finally:
        if gate_read is not None:
            os.close(gate_read)
        if ready_read is not None:
            os.close(ready_read)
        if ready_write is not None:
            os.close(ready_write)
        if gate_write is not None:
            os.close(gate_write)
        if proc is not None and (interrupted or gate_write is not None):
            _stop_process_group(proc, proc.pid)
        if foreground_changed:
            _set_foreground(tty_fd, original_foreground)
        if previous_int is not None:
            signal.signal(signal.SIGINT, previous_int)


def run(cmd, show=True, *, child_env=None):
    env = os.environ.copy()
    env.pop("VIRTUAL_ENV", None)
    env.update(
        {
            "NLM_OUT_ROOT": str(S["out_root"]),
            "NLM_BOOK": S["book"],
            "PYTHONUTF8": "1",
            "PYTHONUNBUFFERED": "1",
        }
    )
    if child_env:
        env.update(child_env)
    if show:
        ui.command(show_cmd(cmd))
    try:
        if IS_WIN:
            # Windows process-tree cancellation remains on the existing path.
            return subprocess.run(cmd, env=env, cwd=common.REPO_ROOT).returncode
        return _run_posix(cmd, env)
    except KeyboardInterrupt:
        ui.warn("(đã dừng)", lead=True)
        return 130
    except FileNotFoundError:
        ui.error(f"Không tìm thấy lệnh: {cmd[0]}")
        return 127


def exec_uv(*args, pause_on_error=False, child_env=None):
    if not need_uv():
        return 1
    rc = run(
        [UV, "run", "--project", str(common.REPO_ROOT), *args],
        child_env=child_env,
    )
    if rc != 0:
        ui.error(f"Chức năng kết thúc với mã lỗi {rc}.", lead=True)
        if pause_on_error:
            pause()
    return rc


def open_folder(path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    try:
        if IS_WIN:
            os.startfile(str(path.resolve()))  # noqa: S606
        elif IS_WSL:
            subprocess.run(
                ["explorer.exe", "."],
                cwd=path,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        elif IS_MAC:
            subprocess.run(["open", str(path)])
        else:
            subprocess.run(
                ["xdg-open", str(path)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
    except Exception as e:  # noqa: BLE001
        ui.error(f"Không mở được thư mục: {e}")


def edit_file(path):
    path = Path(path)
    if not path.exists():
        path.write_text("# Danh sách (mỗi dòng một bài)\n", encoding="utf-8")
    editor = os.environ.get("EDITOR") or ("notepad" if IS_WIN else "nano")
    try:
        subprocess.run([editor, str(path)])
    except FileNotFoundError:
        ui.error(
            f"Không thấy trình soạn thảo '{editor}'.",
            "Đặt biến EDITOR hoặc mở file này bằng "
            f"chương trình bất kỳ:\n  {path.resolve()}",
        )
        pause()
        return
    if IS_WIN:
        ask("  Lưu file xong (đóng Notepad) rồi nhấn Enter để tiếp tục... ")


def view_text(path):
    path = Path(path)
    if not path.exists():
        ui.error(f"Không thấy {path}")
        return
    if shutil.which("less"):
        subprocess.run(["less", "-R", str(path)])
    elif IS_WIN:
        subprocess.run(["notepad", str(path)])
    else:
        print(path.read_text(encoding="utf-8"))


# ------------------------------------------------------------------ 1-4. hướng dẫn, cài đặt, OCR
def show_guide():
    view_text(common.TOOLKIT_DIR / "README.md")


def setup_nlm():
    clear()
    ui.heading("Cài & set-up notebooklm-py", gap=False)
    exec_uv("src/ingest/setup_notebooklm.py")
    if not get_id():
        ui.warn("Bước tiếp theo:", "chọn [17] ở menu chính để đặt ID notebook.", lead=True)


def setup_ocr():
    clear()
    ui.heading("Cài & set-up OCR", gap=False)
    exec_uv("src/ingest/setup_ocr.py")
    ocr_ready(refresh=True)


def do_ocr():
    clear()
    ui.heading("OCR PDF")
    if not ocr_ready(refresh=True):
        ui.error(
            "OCR chưa sẵn sàng",
            "(thiếu Tesseract tiếng Việt hoặc Ghostscript). "
            "Hãy chọn [3] ở menu chính trước.",
        )
        return
    paths = common.prompt_dropped_paths(
        "  Chọn thư mục chứa các file PDF:",
        "any",
        [".pdf"],
        False,
        common.DEFAULT_INPUT_PDFS,
    )
    if paths == []:
        return
    d = paths[0] if paths else common.DEFAULT_INPUT_PDFS
    if d.is_file():
        parent = d.parent
        print(f"  Đã thả file; OCR nhận thư mục nên sẽ dùng thư mục cha: {parent}")
        if not yes("Dùng thư mục này?"):
            return
        d = parent
    if d == common.DEFAULT_INPUT_PDFS and d.is_dir():
        if not any(p.suffix.lower() == ".pdf" for p in d.iterdir()):
            print(
                "\n  input_pdfs/ đang trống. Mình mở thư mục này, hãy chép các file PDF vào rồi quay lại."
            )
            open_folder(d)
            ask("  Nhấn Enter khi đã chép xong... ")
    exec_uv("src/ingest/ocr_pdfs.py", str(d))
    print()
    if yes("Mở thư mục output_ocr?"):
        open_folder(common.DEFAULT_OUTPUT_OCR)


# ------------------------------------------------------------------ 5. PDF -> Markdown bằng Gemini
ENV_FILE = common.TOOLKIT_DIR / ".env"
KEY_NAMES = ("GEMINI_API_KEYS", "GEMINI_API_KEY", "GOOGLE_API_KEY")
GITIGNORE_PATTERNS = [
    ".env",
    ".menu_settings.json",
    "workspace/",
    "tessdata/",
    ".cache/",
    "__pycache__/",
]


def has_key():
    """Đã có GEMINI_API_KEY (biến môi trường hoặc trong file .env) chưa."""
    if any(os.environ.get(k) for k in KEY_NAMES):
        return True
    try:
        for line in ENV_FILE.read_text(encoding="utf-8-sig").splitlines():
            m = re.match(
                r"^\s*(?:export\s+)?(?:GEMINI_API_KEYS|GEMINI_API_KEY|GOOGLE_API_KEY)\s*=\s*(\S+)",
                line,
            )
            if m and m.group(1).strip("\"'"):
                return True
    except OSError:
        pass
    return False


def ensure_ignored(*patterns):
    """Thêm các mẫu vào .gitignore nếu chưa có. Trả về danh sách mẫu vừa thêm."""
    gi = common.TOOLKIT_DIR / ".gitignore"
    existing = gi.read_text(encoding="utf-8").splitlines() if gi.exists() else []
    add = [p for p in patterns if p not in existing]
    if add:
        gi.write_text("\n".join(existing + add) + "\n", encoding="utf-8")
    return add


def has_paid_key():
    """Đã có GEMINI_PAID_API_KEY (biến môi trường hoặc trong file .env) chưa."""
    if os.environ.get("GEMINI_PAID_API_KEY"):
        return True
    try:
        for line in ENV_FILE.read_text(encoding="utf-8-sig").splitlines():
            m = re.match(r"^\s*(?:export\s+)?GEMINI_PAID_API_KEY\s*=\s*(\S+)", line)
            if m and m.group(1).strip("\"'"):
                return True
    except OSError:
        pass
    return False


def has_groq_key():
    """Đã có GROQ_API_KEYS (biến môi trường hoặc trong file .env) chưa."""
    if os.environ.get("GROQ_API_KEYS"):
        return True
    try:
        for line in ENV_FILE.read_text(encoding="utf-8-sig").splitlines():
            m = re.match(r"^\s*(?:export\s+)?GROQ_API_KEYS\s*=\s*(\S+)", line)
            if m and m.group(1).strip("\"'"):
                return True
    except OSError:
        pass
    return False


def md_out_dir():
    return Path(S["md_out"] or str(common.OUTPUT_MD_DIR))


def run_md(*extra):
    """Chạy process_book.py với các công tắc đã chọn trong menu."""
    if not need_uv():
        return 1
    if "--merge-only" not in extra and not has_key():
        ui.error("Chưa có GEMINI_API_KEY.", "Hãy chọn [7] trong menu này để đặt key.")
        return 1
    flags = []
    if S["md_split"]:
        flags.append("--split")
    if S["md_paid"]:
        flags.append("--allow-paid")
    if S["md_model"]:
        flags += ["--model", S["md_model"]]
    if S["md_out"]:
        flags += ["--out", S["md_out"]]
    inputs = []
    for value in extra:
        if isinstance(value, (list, tuple)):
            inputs.extend(str(item) for item in value if item)
        elif value:
            inputs.append(str(value))
    return exec_uv("src/ingest/process_book.py", *flags, *inputs)


def md_ask_input():
    paths = common.prompt_dropped_paths(
        "  Chọn thư mục (hoặc một/nhiều file) PDF cần chuyển sang Markdown:",
        "any",
        [".pdf"],
        True,
        common.DEFAULT_INPUT_PDFS,
    )
    return None if paths is None else paths


def md_set_key(*, pause_on_success=True):
    print("  Tạo key miễn phí tại: https://aistudio.google.com/apikey")
    print("  (khi dán key sẽ không hiện ký tự trên màn hình)")
    try:
        print(
            "  (nhiều key từ nhiều Project: dán cách nhau dấu phẩy, ví dụ key1,key2,key3)"
        )
        key = getpass.getpass("  Dán GEMINI_API_KEY (Enter để hủy): ")
    except (EOFError, KeyboardInterrupt):
        print()
        return
    key = re.sub(r"\s+", "", key)
    if not key:
        return
    lines = []
    if ENV_FILE.exists():
        lines = [
            ln
            for ln in ENV_FILE.read_text(encoding="utf-8-sig").splitlines()
            if not re.match(r"^\s*(?:export\s+)?GEMINI_API_KEYS?\s*=", ln)
        ]
    lines.append(f"{'GEMINI_API_KEYS' if ',' in key else 'GEMINI_API_KEY'}={key}")
    ENV_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")
    try:
        os.chmod(ENV_FILE, 0o600)
    except OSError:
        pass
    added = ensure_ignored(".env")
    ui.ok(
        "Đã lưu key vào .env"
        + (
            " và thêm .env vào .gitignore."
            if added
            else " (.env đã có trong .gitignore)."
        )
    )
    if pause_on_success:
        ask("  Nhấn Enter để tiếp tục... ")


def md_set_paid_key():
    print(
        "  Key TRẢ PHÍ (Project có bật billing) chỉ được dùng khi mọi key miễn phí đã hết quota ngày,"
    )
    print(
        "  và chỉ khi mục [13] đang BẬT. Mỗi lần chạy có trần số trang (--paid-max-pages, mặc định 300)."
    )
    try:
        key = getpass.getpass("  Dán GEMINI_PAID_API_KEY (Enter để hủy): ")
    except (EOFError, KeyboardInterrupt):
        print()
        return
    key = re.sub(r"\s+", "", key)
    if not key:
        return
    lines = []
    if ENV_FILE.exists():
        lines = [
            ln
            for ln in ENV_FILE.read_text(encoding="utf-8-sig").splitlines()
            if not re.match(r"^\s*(?:export\s+)?GEMINI_PAID_API_KEY\s*=", ln)
        ]
    lines.append(f"GEMINI_PAID_API_KEY={key}")
    ENV_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")
    try:
        os.chmod(ENV_FILE, 0o600)
    except OSError:
        pass
    ensure_ignored(".env")
    ui.ok("Đã lưu GEMINI_PAID_API_KEY vào .env.")
    ask("  Nhấn Enter để tiếp tục... ")


def md_set_groq_key():
    print(
        "  Groq Vision là dự phòng khi Gemini từ chối chép một trang vì RECITATION (Groq không có bộ lọc này)."
    )
    print("  Tạo key miễn phí tại: https://console.groq.com/keys")
    print("  Nhiều key: dán cách nhau dấu phẩy, ví dụ key1,key2")
    try:
        key = getpass.getpass("  Dán GROQ_API_KEYS (Enter để hủy): ")
    except (EOFError, KeyboardInterrupt):
        print()
        return
    key = re.sub(r"\s+", "", key)
    if not key:
        return
    lines = []
    if ENV_FILE.exists():
        lines = [
            ln
            for ln in ENV_FILE.read_text(encoding="utf-8-sig").splitlines()
            if not re.match(r"^\s*(?:export\s+)?GROQ_API_KEYS\s*=", ln)
        ]
    lines.append(f"GROQ_API_KEYS={key}")
    ENV_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")
    try:
        os.chmod(ENV_FILE, 0o600)
    except OSError:
        pass
    ensure_ignored(".env")
    ui.ok("Đã lưu GROQ_API_KEYS vào .env.")
    ask("  Nhấn Enter để tiếp tục... ")


def md_set_model():
    print("  Tên model Gemini. Có thể ghi nhiều model cách nhau dấu phẩy, ví dụ:")
    print("      gemini-3.8-flash,gemini-3.6-flash")
    print(
        "  Model đầu hết quota ngày thì tự chuyển sang model sau; model không tồn tại thì bị bỏ qua."
    )
    print(
        "  Enter (để trống) = dùng mặc định của script. Xem tên model hiện có bằng mục [9].\n"
    )
    m = re.sub(r"\s+", "", ask("  Model: "))
    if re.fullmatch(r"[A-Za-z0-9._,-]*", m):
        S["md_model"] = m
        save_settings()
    else:
        ui.error("Tên model không hợp lệ", "(chỉ gồm chữ, số, . _ - và dấu phẩy).")
        ask("  Nhấn Enter để tiếp tục... ")


def md_set_out():
    print(
        "  Thư mục lưu Markdown (có thể là thư mục trong vault Obsidian; C:\\... cũng được)."
    )
    print("  Enter để quay về mặc định (output_md trong toolkit).")
    p = ask("  Thư mục: ")
    S["md_out"] = common.to_wsl_path(p) if p else ""
    if S["md_out"]:
        Path(S["md_out"]).mkdir(parents=True, exist_ok=True)
    save_settings()


def md_gitignore():
    added = ensure_ignored(*GITIGNORE_PATTERNS)
    if added:
        ui.ok("Đã thêm vào .gitignore: " + ", ".join(added))
    else:
        ui.ok(".gitignore đã có đủ các mẫu cần thiết.")
    print(
        "  Lưu ý: .gitignore chỉ có tác dụng với file CHƯA được git theo dõi. Nếu đã `git add` trước đó,"
    )
    print("  chạy thêm:  git rm -r --cached input_pdfs output_ocr output_md ket_qua")
    pause()


def md_menu():
    while True:
        clear()
        ui.render_menu(
            "PDF → MARKDOWN (GEMINI)",
            [
                Section(
                    "Chuyển PDF → Markdown",
                    [
                        Item("1", "Chạy thử vài trang (--test, không lưu gì)"),
                        Item("2", "Chuyển toàn bộ PDF thành Markdown"),
                        Item("3", "Chọn sách / khoảng trang cụ thể"),
                        Item("4", "Làm lại từ đầu, bỏ tiến độ cũ (--force)"),
                        Item("5", "Chỉ gộp lại từ các trang đã có (không gọi API)"),
                    ],
                ),
                Section(
                    "Thiết lập",
                    [
                        Item("6", "Chia file theo chương (H1)", state=onoff(S["md_split"])),
                        Item("7", "Đặt GEMINI_API_KEY"),
                        Item("8", "Đặt model"),
                        Item("9", "Liệt kê model dùng được với key của tôi"),
                        Item("10", "Mở thư mục đầu ra trong Explorer"),
                        Item("11", "Đặt thư mục đầu ra Markdown"),
                        Item("12", "Thêm .env và thư mục dữ liệu vào .gitignore"),
                        Item(
                            "13",
                            "Cho phép key trả phí khi hết quota",
                            state=onoff(S["md_paid"]),
                        ),
                        Item("14", "Đặt GEMINI_PAID_API_KEY"),
                        Item("15", "Đặt GROQ_API_KEYS (dự phòng RECITATION)"),
                    ],
                ),
            ],
            status=[
                ("Model", short(S["md_model"] or "mặc định", 30)),
                ("Key", yn(has_key())),
                ("Đầu ra", short(S["md_out"] or common.OUTPUT_MD_DIR.name, 40)),
                ("Key trả phí", yn(has_paid_key())),
                ("Cho phép dùng", onoff(S["md_paid"])),
                ("Groq", yn(has_groq_key())),
            ],
        )
        ch = ui.choice()
        if ch == "1":
            clear()
            p = md_ask_input()
            if p == []:
                pause()
                continue
            tp = ask("  Trang để thử (Enter = 3 trang đầu, ví dụ 12 hoặc 10-12): ")
            run_md(p, "--test", *(["--pages", tp] if tp else []))
            pause()
        elif ch == "2":
            clear()
            p = md_ask_input()
            if p == []:
                pause()
                continue
            run_md(p)
            pause()
        elif ch == "3":
            clear()
            p = md_ask_input()
            if p == []:
                pause()
                continue
            bk = ask("  Tên sách (một phần tên file, Enter = tất cả): ")
            pg = ask("  Khoảng trang (ví dụ 1-20,25; Enter = tất cả): ")
            extra = []
            if bk:
                extra += ["--book", bk]
            if pg:
                extra += ["--pages", pg]
            run_md(p, *extra)
            pause()
        elif ch == "4":
            clear()
            p = md_ask_input()
            if p == []:
                pause()
                continue
            if yes("Xóa tiến độ cũ và làm lại TẤT CẢ trang?"):
                run_md(p, "--force")
                pause()
        elif ch == "5":
            clear()
            p = md_ask_input()
            if p == []:
                pause()
                continue
            run_md(p, "--merge-only")
            pause()
        elif ch == "6":
            toggle("md_split")
        elif ch == "7":
            md_set_key()
        elif ch == "8":
            md_set_model()
        elif ch == "9":
            clear()
            if need_uv():
                if has_key():
                    exec_uv("src/ingest/process_book.py", "--list-models")
                else:
                    ui.error("Chưa có GEMINI_API_KEY.", "Hãy chọn [7] để đặt key trước.")
            pause()
        elif ch == "10":
            open_folder(md_out_dir())
        elif ch == "11":
            md_set_out()
        elif ch == "12":
            md_gitignore()
        elif ch == "13":
            toggle("md_paid")
        elif ch == "14":
            md_set_paid_key()
        elif ch == "15":
            md_set_groq_key()
        elif ch in ("0", "q"):
            return


# ------------------------------------------------------------------ 7. kiểm tra sách
def book_menu():
    while True:
        clear()
        ui.render_menu(
            "KIỂM TRA SÁCH: ĐỌC MỤC LỤC",
            [
                Section(
                    "Mục lục & PDF",
                    [
                        Item("1", "Đọc mục lục từ NotebookLM (in ra + lưu file)"),
                        Item(
                            "2",
                            f"Đọc mục lục và GHI vào {common.GIAO_TRINH_FILE.name} (có sao lưu)",
                        ),
                        Item("3", "Xem lại mục lục đã lưu lần trước"),
                        Item("4", "Kiểm tra lớp chữ của PDF (trang nào chưa có chữ)"),
                        Item("5", f"Sửa {common.GIAO_TRINH_FILE.name}"),
                    ],
                )
            ],
            status=[
                (
                    "Danh sách chung",
                    f"{common.GIAO_TRINH_FILE.name} ({count_items(common.GIAO_TRINH_FILE.name)} bài)",
                ),
                ("Notebook", id_short()),
            ],
        )
        ch = ui.choice()
        if ch == "1":
            if need_id():
                exec_uv("src/notebook/muc_luc.py")
            pause()
        elif ch == "2":
            if need_id():
                if yes(f"Ghi đè {common.GIAO_TRINH_FILE.name} bằng mục lục đọc được (bản cũ được sao lưu .bak)?"):
                    exec_uv("src/notebook/muc_luc.py", "--apply")
            pause()
        elif ch == "3":
            view_text(out_root() / "muc_luc" / "muc_luc.md")
            pause()
        elif ch == "4":
            print(
                "  Nhập đường dẫn file PDF hoặc thư mục (Enter = tự tìm trong output_ocr/ rồi input_pdfs/)"
            )
            paths = common.prompt_dropped_paths(
                "  Chọn một hoặc nhiều file PDF hoặc thư mục:",
                "any",
                [".pdf"],
                True,
                "tự tìm trong output_ocr/ rồi input_pdfs/",
            )
            if paths == []:
                pause()
                continue
            exec_uv("src/ingest/check_pdf.py", *(str(path) for path in paths or []))
            pause()
        elif ch == "5":
            edit_file(common.CONFIG_DIR / common.GIAO_TRINH_FILE.name)
        elif ch in ("0", "q"):
            return


# ------------------------------------------------------------------ 8-12. các chức năng tạo nội dung
FEATURES = {
    "giang": dict(
        title="GIẢNG BÀI",
        cmd=["src/notebook/giang_bai.py"],
        files=[common.GIANG_BAI_FILE.name],
        out="giang_bai",
    ),
    "hoi": dict(
        title="TẠO CÂU HỎI",
        cmd=["src/notebook/tao_cau_hoi.py"],
        files=[common.CAU_HOI_FILE.name, "cauhoi.txt"],
        out="cau_hoi",
    ),
    "mindmap": dict(
        title="TẠO MINDMAP",
        cmd=["src/notebook/tao_media.py", "mindmap"],
        files=[common.MINDMAPS_FILE.name],
        out="mindmap",
    ),
    "infographic": dict(
        title="TẠO INFOGRAPHIC",
        cmd=["src/notebook/tao_media.py", "infographic"],
        files=[common.INFOGRAPHICS_FILE.name],
        out="infographic",
    ),
    "video": dict(
        title="TẠO VIDEO",
        cmd=["src/notebook/tao_media.py", "video"],
        files=[common.VIDEOS_FILE.name],
        out="video",
    ),
}
MEDIA = ("mindmap", "infographic", "video")


def build_flags(kind):
    flags = []
    if kind in ("giang", "hoi") and S["strip"]:
        flags.append("--strip-cite")
    if S["fm"]:
        flags.append("--frontmatter")
    if S["obs"]:
        flags += ["--obsidian", "--book", S["book"]]
    if kind == "hoi":
        flags += ["--mode", S["quiz_mode"], "--quiz-format", S["quiz_fmt"]]
    if kind == "mindmap":
        flags += ["--mm-kind", S["mm_kind"]]
    return flags


def run_feature(kind, *extra):
    if not need_uv() or not need_id():
        return
    exec_uv(*FEATURES[kind]["cmd"], *build_flags(kind), *extra)


def feature_menu(kind):
    f = FEATURES[kind]
    while True:
        clear()
        lst = pick_list(*f["files"])
        test_label = (
            "Tạo thử bài đầu tiên (vẫn lưu file)"
            if kind in MEDIA
            else "Chạy thử 1 bài đầu tiên (--test)"
        )
        run_items = [
            Item("1", test_label),
            Item("2", "Chạy toàn bộ danh sách"),
            Item("3", "Chạy một số bài (ví dụ 1,3-5)"),
            Item("4", "Làm lại toàn bộ, kể cả bài đã xong (--force)"),
        ]
        list_items = [
            Item("5", f"Sửa danh sách riêng ({f['files'][0]})"),
            Item("6", f"Sửa danh sách chung ({common.GIAO_TRINH_FILE.name})"),
        ]
        option_items = []
        if kind in ("giang", "hoi"):
            option_items.append(Item("7", "Xóa số trích dẫn [1]", state=onoff(S["strip"])))
        option_items.append(
            Item("8", "Thêm frontmatter (không Obsidian)", state=onoff(S["fm"]))
        )
        if kind == "hoi":
            option_items += [
                Item("9", "Chế độ  (md / quiz / both)", state=S["quiz_mode"]),
                Item("10", "Định dạng Quiz", state=S["quiz_fmt"]),
            ]
        if kind == "mindmap":
            option_items.append(Item("9", "Loại mindmap", state=S["mm_kind"]))
        if kind in MEDIA:
            option_items.append(Item("a", "Xem tham số API của thư viện (gỡ lỗi)"))
        ui.render_menu(
            f["title"],
            [
                Section("Chạy", run_items),
                Section("Danh sách", list_items),
                Section("Tùy chọn", option_items),
            ],
            status=[
                ("Danh sách", f"{lst} ({count_items(lst)} mục)"),
                ("Notebook", id_short()),
                ("Đầu ra", short(out_root() / f["out"], 34)),
                ("Obsidian", onoff(S["obs"])),
            ],
        )

        ch = ui.choice()
        if ch == "1":
            run_feature(kind, "--test")
            pause()
        elif ch == "2":
            run_feature(kind)
            pause()
        elif ch == "3":
            only = ask("  Nhập số thứ tự bài (ví dụ 1,3-5): ")
            if only:
                run_feature(kind, "--only", only)
                pause()
        elif ch == "4":
            if yes("Làm lại TẤT CẢ và ghi đè file cũ?"):
                run_feature(kind, "--force")
                pause()
        elif ch == "5":
            edit_file(common.CONFIG_DIR / f["files"][0])
        elif ch == "6":
            edit_file(common.CONFIG_DIR / common.GIAO_TRINH_FILE.name)
        elif ch == "7" and kind in ("giang", "hoi"):
            toggle("strip")
        elif ch == "8":
            toggle("fm")
        elif ch == "9" and kind == "hoi":
            cycle("quiz_mode")
        elif ch == "9" and kind == "mindmap":
            cycle("mm_kind")
        elif ch == "10" and kind == "hoi":
            cycle("quiz_fmt")
        elif ch == "a" and kind in MEDIA:
            run_feature(kind, "--api-info")
            pause()
        elif ch in ("0", "q"):
            return


# ------------------------------------------------------------------ 17. Obsidian
def obsidian_menu():
    while True:
        clear()
        ui.render_menu(
            "OBSIDIAN: ĐỒNG BỘ VÀO VAULT",
            [
                Section(
                    "Thao tác",
                    [
                        Item("1", "Bật/tắt chế độ Obsidian"),
                        Item("2", "Đặt thư mục đầu ra (thư mục trong vault)"),
                        Item("3", "Đặt tên note sách"),
                        Item("4", "Cập nhật note mục lục của sách ngay"),
                        Item("5", "Mở thư mục đầu ra trong Explorer"),
                    ],
                )
            ],
            status=[
                ("Chế độ Obsidian", onoff(S["obs"])),
                ("Thư mục đầu ra", short(S["out_root"], 38)),
                ("Tên note sách", short(S["book"], 38)),
            ],
            notes=[
                "Khi BẬT: thêm frontmatter, đổi trích dẫn [1] thành [[wikilink]] về note sách, "
                "liên kết ngược về chương, và tạo note mục lục (Chương > Bài) gom mọi file."
            ],
        )
        ch = ui.choice()
        if ch == "1":
            toggle("obs")
        elif ch == "2":
            print(
                "  Dán đường dẫn thư mục trong vault (dạng C:\\... của Windows cũng được)."
            )
            print("  Enter để quay về mặc định (ket_qua trong toolkit).")
            p = ask("  Thư mục: ")
            S["out_root"] = common.to_wsl_path(p) if p else DEFAULTS["out_root"]
            Path(S["out_root"]).mkdir(parents=True, exist_ok=True)
            save_settings()
        elif ch == "3":
            n = ask("  Tên note sách (Enter = giữ nguyên): ")
            if n:
                S["book"] = n
                save_settings()
        elif ch == "4":
            exec_uv(
                "src/sync/cap_nhat_obsidian.py",
                "--out-root",
                str(S["out_root"]),
                "--book",
                S["book"],
            )
            pause()
        elif ch == "5":
            open_folder(out_root())
        elif ch in ("0", "q"):
            return


# ------------------------------------------------------------------ 18. ID notebook
def set_id():
    while True:
        clear()
        ui.render_menu(
            "ĐẶT ID NOTEBOOK",
            [
                Section(
                    "Thao tác",
                    [
                        Item("1", "Liệt kê notebook của tôi (để xem ID)"),
                        Item("2", "Nhập ID hoặc URL notebook"),
                        Item("3", "Làm mới tên notebook từ ID hiện tại"),
                    ],
                )
            ],
            status=[
                ("ID hiện tại", id_short()),
                ("Notebook", common.get_notebook_name()),
            ],
        )
        ch = ui.choice()
        if ch == "1":
            if need_uv():
                run(
                    [UV, "tool", "run", "--from", "notebooklm-py", "notebooklm", "list"]
                )
            pause()
        elif ch == "2":
            raw = ask("  Dán ID hoặc URL notebook: ")
            if raw:
                (common.CONFIG_DIR / common.NOTEBOOK_ID_FILE.name).write_text(
                    raw + "\n", encoding="utf-8"
                )
                ui.ok(f"Đã lưu. ID hiện tại: {id_short()}")
                name = common.refresh_notebook_name()
                if name.startswith("(chưa"):
                    ui.warn(
                        "Chưa lấy được tên notebook.",
                        "ID đã lưu. Kiểm tra đăng nhập rồi chọn [3] để làm mới.",
                        lead=True,
                    )
                pause()
        elif ch == "3":
            if not get_id():
                ui.warn("Chưa có ID notebook.", "Đặt ID ở mục 2 trước.", lead=True)
            else:
                name = common.refresh_notebook_name()
                if name.startswith("(chưa"):
                    ui.warn(
                        "Chưa lấy được tên notebook.",
                        "Kiểm tra đăng nhập NotebookLM rồi thử lại.",
                        lead=True,
                    )
                else:
                    ui.ok(f"Đã cập nhật tên notebook: {name}")
            pause()
        elif ch in ("0", "q"):
            return


# ------------------------------------------------------------------ 19. trạng thái
def status():
    clear()
    ui.heading("Kiểm tra trạng thái")
    system = "Windows" if IS_WIN else ("WSL" if IS_WSL else platform.system())

    tess, gs = common.find_tesseract(), common.find_ghostscript()
    langs = common.tesseract_langs(tess) if tess else []
    has_vie = "vie" in langs
    _ocr_cache["ready"] = bool(tess and gs and has_vie)
    has_login = (Path.home() / ".notebooklm").exists()
    notebook_id = get_id()
    uv_version = (
        subprocess.run([UV, "--version"], capture_output=True, text=True).stdout.split()[-1]
        if UV
        else ""
    )

    env_panel = ui.checklist(
        "Môi trường",
        [
            (bool(UV), f"uv {uv_version}" if UV else "chưa cài uv", "chọn [2]"),
            (
                has_login,
                "có dữ liệu đăng nhập NotebookLM (~/.notebooklm)"
                if has_login
                else "chưa đăng nhập NotebookLM",
                "chọn [2]",
            ),
            (bool(tess), f"Tesseract: {tess or 'chưa có'}", "chọn [3]"),
            (bool(gs), f"Ghostscript: {gs or 'chưa có'}", "chọn [3]"),
            (
                has_vie,
                f"Gói tiếng Việt cho Tesseract: {'có' if has_vie else 'chưa có'}",
                "chọn [3]",
            ),
            (
                bool(notebook_id),
                f"ID notebook: {notebook_id}" if notebook_id else "chưa có ID notebook",
                "chọn [17]",
            ),
            (
                has_key(),
                "GEMINI_API_KEY đã được đặt" if has_key() else "chưa có GEMINI_API_KEY",
                "chọn [5] rồi đặt key trong menu",
            ),
        ],
    )

    pdfs = lambda d: (
        sum(1 for p in Path(d).glob("*") if p.suffix.lower() == ".pdf")
        if Path(d).is_dir()
        else 0
    )  # noqa: E731
    md_dir = md_out_dir()
    n_md = (
        sum(1 for p in md_dir.rglob("*.md") if ".pages" not in p.parts)
        if md_dir.is_dir()
        else 0
    )
    data_rows = [
        ("PDF trong input_pdfs/", pdfs(common.DEFAULT_INPUT_PDFS)),
        ("PDF đã OCR trong output_ocr/", pdfs(common.DEFAULT_OUTPUT_OCR)),
        ("File Markdown (Gemini)", n_md),
        ("Thư mục Markdown", md_dir),
        (
            f"Số bài trong {common.GIAO_TRINH_FILE.name}",
            count_items(common.GIAO_TRINH_FILE.name),
        ),
    ]
    for sub in ("giang_bai", "cau_hoi", "mindmap", "infographic", "video"):
        d = out_root() / sub
        n = (
            sum(1 for p in d.iterdir() if p.is_file() and p.name != ".state.json")
            if d.is_dir()
            else 0
        )
        data_rows.append((f"File đã tạo ({sub})", n))

    config_panel = ui.kv_panel(
        "Cấu hình",
        [
            ("Hệ điều hành", system),
            ("Obsidian", onoff(S["obs"])),
            ("Note sách", S["book"]),
            ("Thư mục đầu ra", S["out_root"]),
        ],
    )
    ui.console.print(
        ui.side_by_side(env_panel, ui.stack(config_panel, ui.kv_panel("Dữ liệu", data_rows)))
    )

    print()
    if yes("Kiểm tra phiên đăng nhập trực tuyến (cần mạng, mất vài giây)?"):
        if need_uv():
            run(
                [
                    UV,
                    "tool",
                    "run",
                    "--from",
                    "notebooklm-py[browser]",
                    "notebooklm",
                    "auth",
                    "check",
                    "--test",
                    "--json",
                ]
            )


# ------------------------------------------------------------------ 20. mở thư mục
def open_menu():
    while True:
        targets = {
            "1": common.TOOLKIT_DIR,
            "2": common.DEFAULT_INPUT_PDFS,
            "3": common.DEFAULT_OUTPUT_OCR,
            "4": out_root(),
            "5": out_root() / "giang_bai",
            "6": out_root() / "cau_hoi",
            "7": out_root() / "mindmap",
            "8": out_root() / "infographic",
            "9": out_root() / "video",
            "10": md_out_dir(),
        }
        clear()
        ui.render_menu(
            "MỞ THƯ MỤC",
            [
                Section(
                    "Toolkit & dữ liệu",
                    [
                        Item("1", "Thư mục toolkit"),
                        Item("2", "input_pdfs  (PDF gốc)"),
                        Item("3", "output_ocr  (PDF đã OCR)"),
                        Item("4", f"Thư mục đầu ra gốc ({short(S['out_root'], 24)})"),
                    ],
                ),
                Section(
                    "Kết quả",
                    [
                        Item("5", "giang_bai  (bài giảng)"),
                        Item("6", "cau_hoi  (câu hỏi)"),
                        Item("7", "mindmap"),
                        Item("8", "infographic"),
                        Item("9", "video"),
                        Item("10", "Markdown từ Gemini (output_md)"),
                    ],
                ),
            ],
        )
        ch = ui.choice()
        if ch in targets:
            open_folder(targets[ch])
        elif ch in ("0", "q"):
            return


# ------------------------------------------------------------------ 21. thư mục input/output
def dir_specs():
    root = out_root()
    return [
        (
            "ocr_pdfs",
            "OCR PDF",
            [("input", common.INPUT_PDFS_DIR), ("output", common.OUTPUT_OCR_DIR)],
        ),
        (
            "process_book",
            "PDF → Markdown",
            [
                ("input", common.DEFAULT_INPUT_PDFS),
                ("output", common.DEFAULT_OUTPUT_MD),
            ],
        ),
        (
            "giai_de",
            "Giải đề y khoa",
            [("input", common.DE_THI_DIR), ("output", common.GIAI_DE_DIR)],
        ),
        (
            "bien_tap",
            "Biên tập văn phong",
            [("input", root / "raw"), ("output", root / "polished")],
        ),
        (
            "slides_to_md",
            "Slide → Markdown",
            [("input", common.SLIDES_OUT_DIR), ("output", common.SLIDES_OUT_DIR)],
        ),
        (
            "build_transcript",
            "Làm sạch transcript",
            [("input", common.TRANSCRIPTS_DIR), ("output", common.TRANSCRIPTS_DIR)],
        ),
        ("giang_bai", "Giảng bài", [("output", root / "giang_bai")]),
        ("tao_cau_hoi", "Tạo câu hỏi", [("output", root / "cau_hoi")]),
        ("tao_media", "Tạo media", [("output", root)]),
        ("ask_notebook", "Hỏi NotebookLM", [("output", root)]),
        ("generate_artifacts", "Tạo artifact", [("output", root / "artifacts_nguon")]),
        ("muc_luc", "Mục lục", [("output", root / "muc_luc")]),
    ]


def dir_menu():
    while True:
        clear()
        specs = dir_specs()
        values = common.read_dir_config()
        half = (len(specs) + 1) // 2
        ui.render_menu(
            "SỬA THƯ MỤC INPUT/OUTPUT",
            [
                Section(
                    "Nhập liệu & xử lý",
                    [
                        Item(str(i), label)
                        for i, (_, label, _) in enumerate(specs[:half], 1)
                    ],
                ),
                Section(
                    "Tạo nội dung",
                    [
                        Item(str(i), label)
                        for i, (_, label, _) in enumerate(specs[half:], half + 1)
                    ],
                ),
            ],
            notes=[
                "Enter để dùng thư mục mặc định; đường dẫn tương đối tính từ toolkit",
                "Có thể kéo thả nhiều file; dán đường dẫn Windows dạng C:\\... cũng được",
            ],
        )
        choice = ask("  Chọn lệnh cần sửa: ").lower()
        if choice in ("0", "q"):
            return
        if not choice.isdigit() or not 1 <= int(choice) <= len(specs):
            continue
        key_base, label, fields = specs[int(choice) - 1]
        clear()
        ui.heading(label)
        for field, default in fields:
            key = f"{key_base}_{field}"
            current = values.get(key, "")
            print(f"  {field.upper()}: {current or '(mặc định)'}")
            rules = {
                "ocr_pdfs_input": ("any", [".pdf"], False),
                "process_book_input": ("any", [".pdf"], True),
                "giai_de_input": ("any", [".pdf", ".md", ".txt", ".docx"], True),
                "bien_tap_input": ("any", [".md"], True),
                "slides_to_md_input": ("any", [".pptx", ".ppt", ".pdf"], True),
            }
            if key in rules:
                kind, exts, allow_multiple = rules[key]
                paths = common.prompt_dropped_paths(
                    f"  Nhập input {field}:",
                    kind,
                    exts,
                    allow_multiple,
                    default,
                )
                if paths is None:
                    common.write_dir_config(key, "")
                    ui.ok(f"Đã lưu: {key}=(mặc định)")
                    continue
                if not paths:
                    ui.warn(
                        "Không có đường dẫn hợp lệ; giữ nguyên cấu hình hiện tại.",
                        lead=True,
                    )
                    continue
                if key == "ocr_pdfs_input" and paths[0].is_file():
                    parent = paths[0].parent
                    print(
                        f"  Đã thả file; lệnh OCR chỉ nhận thư mục nên sẽ dùng thư mục cha: {parent}"
                    )
                    if not yes("Dùng thư mục này?"):
                        continue
                    paths = [parent]
                common.write_dir_config(key, "|".join(str(path) for path in paths))
                ui.ok(f"Đã lưu: {key}={' | '.join(map(str, paths))}")
                continue
            print(f"  Nhập thư mục {field} (Enter = {default}):")
            raw = ask("  Đường dẫn: ")
            if not raw:
                common.write_dir_config(key, "")
                ui.ok(f"Đã lưu: {key}=(mặc định)")
                continue
            path = common.to_wsl_path(raw)
            if field == "input" and not path.is_dir():
                ui.error("Thư mục input không tồn tại:", str(path))
                continue
            if field == "output" and not path.exists():
                if yes(f"Thư mục chưa có. Tạo {path}?"):
                    path.mkdir(parents=True, exist_ok=True)
                else:
                    continue
            if not path.is_dir():
                ui.error("Đường dẫn không phải thư mục:", str(path))
                continue
            common.write_dir_config(key, str(path))
            ui.ok(f"Đã lưu: {key}={path}")
        pause()


# ------------------------------------------------------------------ menu chính
def run_benh_an_sv():
    clear()
    ui.heading("Xử lý bệnh án bệnh viện")
    paths = common.prompt_dropped_paths(
        "  Chọn file bệnh án (.pdf/.txt/.md):",
        "file",
        [".pdf", ".txt", ".md"],
        False,
        "hủy",
    )
    if not paths:
        print("  Đã hủy, chưa chọn file bệnh án.")
        return
    case_path = paths[0]
    if not case_path.is_absolute():
        case_path = common.ROOT_DIR / case_path
    if not case_path.is_file():
        ui.error("Không tìm thấy file:", str(case_path))
        return
    if case_path.suffix.lower() not in {".pdf", ".txt", ".md"}:
        ui.error("Định dạng không hỗ trợ.", "Chỉ nhận file .pdf, .txt hoặc .md.")
        return

    symptoms_input = ask(
        "  Triệu chứng chỉ định (tên cách nhau dấu phẩy, Enter = tự chọn theo lý do nhập viện): "
    )
    ly_do = (
        ""
        if symptoms_input
        else ask("  Lý do nhập viện nhập tay (Enter = tự tách từ bệnh án): ")
    )

    effort = ask("  Mức suy luận [high/max] (Enter = max): ").lower() or "max"
    while effort not in {"high", "max"}:
        print("  Hãy nhập high hoặc max.")
        effort = ask("  Mức suy luận [high/max] (Enter = max): ").lower() or "max"

    default_out = common.KET_QUA_DIR / "benh_an_sv"
    raw_out = ask(f"  Thư mục kết quả (Enter = {default_out}): ")
    out_dir = common.to_wsl_path(raw_out) if raw_out else default_out
    if not out_dir.is_absolute():
        out_dir = common.ROOT_DIR / out_dir

    force = yes("Chạy lại từ đầu, bỏ kết quả cũ?")

    case_out = out_dir / case_path.stem
    log_path = case_out / "benh_an_sv.log"
    args = [
        "-m",
        "src.llm.benh_an_bv",
        str(case_path),
        "--out",
        str(out_dir),
        "--effort",
        effort,
        "--log",
        str(log_path),
    ]
    if symptoms_input:
        args += ["--symptoms", symptoms_input]
    elif ly_do:
        args += ["--ly-do", ly_do]
    if force:
        args.append("--force")

    rc = exec_uv(*args)
    print(f"\n  Log chi tiết: {log_path}")
    if rc == 0:
        print(f"  Kết quả nằm trong: {case_out}")
        print("  Mở file 04_gui_claude.md để dán sang Claude kiểm tra chéo.")


def _can_prompt_for_exam_input() -> bool:
    return bool(
        getattr(sys.stdin, "isatty", lambda: False)()
        and getattr(sys.stdout, "isatty", lambda: False)()
        and not os.getenv("CI")
    )


def run_exam_solver():
    clear()
    ui.heading("Giải đề y khoa — 5 bước (NotebookLM + LLM)")
    supported = (".pdf", ".md", ".txt", ".docx")
    defaults, _ = common.resolve_inputs("giai_de_input", common.DE_THI_DIR, None)
    already_validated = False
    if _can_prompt_for_exam_input():
        selected = common.prompt_dropped_paths(
            "Chọn file hoặc thư mục đề thi:",
            "any",
            supported,
            True,
            " | ".join(map(str, defaults)),
        )
        if selected is None:
            input_paths = defaults
        elif not selected:
            ui.warn("Không có đường dẫn hợp lệ; chưa chạy giải đề.", lead=True)
            return 1
        else:
            input_paths = selected
            already_validated = True
    else:
        input_paths = defaults

    if already_validated:
        valid_paths = input_paths
    else:
        valid_paths = []
        use_spinner = _can_prompt_for_exam_input() and len(input_paths) <= 3
        for path in input_paths:
            if use_spinner:
                with ui.path_status(f"Đang kiểm tra {path}"):
                    time.sleep(0.15)
                    valid, rejected = common.validate_paths(
                        [path], kind="any", exts=supported
                    )
            else:
                valid, rejected = common.validate_paths(
                    [path], kind="any", exts=supported
                )
            if valid:
                ui.path_result(valid[0], valid=True)
                valid_paths.append(valid[0])
            else:
                path_text, reason = rejected[0] if rejected else (str(path), "Đường dẫn không hợp lệ")
                ui.path_result(
                    path_text,
                    valid=False,
                    detail="File not founded" if reason == "Đường dẫn không tồn tại" else reason,
                )
    if not valid_paths:
        ui.error("Không có đường dẫn input hợp lệ.", lead=True)
        print("  Hãy kiểm tra giai_de_input trong config/dir.txt hoặc chọn lại đường dẫn.")
        print(f"  Thư mục mặc định: {common.DE_THI_DIR.resolve()}")
        return 1
    args = ["-m", "src.llm.exam_solver", "--in", *(str(path) for path in valid_paths)]
    return exec_uv(*args)


def main_menu():
    system = "Windows" if IS_WIN else ("WSL" if IS_WSL else platform.system())
    pretty = system
    full_menu = "--full" in sys.argv[1:]
    try:
        for line in Path("/etc/os-release").read_text(encoding="utf-8").splitlines():
            if line.startswith("PRETTY_NAME="):
                pretty = f"{line.split('=', 1)[1].strip(chr(34))} ({'WSL' if IS_WSL else 'Linux'})"
    except Exception:  # noqa: BLE001
        if IS_WIN:
            pretty = f"Windows {platform.release()}"

    # Một nơi khai báo cả nhãn lẫn hành vi: phím nào làm gì nằm ngay cạnh nhau.
    sections = [
        Section(
            "CÀI ĐẶT & NHẬP LIỆU",
            [
                Item("1", "Hướng dẫn (README.md)", action=show_guide),
                Item("2", "Cài & set-up notebooklm-py", action=setup_nlm),
                Item("3", "Cài & set-up OCR", action=setup_ocr),
                Item("4", "OCR PDFs (cả thư mục)", action=do_ocr),
                Item("5", "PDF → Markdown bằng Gemini (process_book.py)", action=md_menu, submenu=True),
                Item(
                    "6",
                    "Xử lý Slide, Video Bài giảng Giảng viên",
                    action=lambda: exec_uv("src/menus/menu_nguon_gv.py", pause_on_error=False),
                    submenu=True,
                ),
            ],
        ),
        Section(
            "Gemini Notebook",
            [
                Item("7", "Kiểm tra sách: đọc mục lục Chương/Bài", action=book_menu, submenu=True),
                Item("8", "Giảng bài NotebookLM", action=lambda: feature_menu("giang"), submenu=True),
                Item("9", "Tạo câu hỏi NotebookLM", action=lambda: feature_menu("hoi"), submenu=True),
                Item("10", "Tạo Mindmap", action=lambda: feature_menu("mindmap"), submenu=True),
                Item("11", "Tạo Infographic", action=lambda: feature_menu("infographic"), submenu=True),
                Item("12", "Tạo Video", action=lambda: feature_menu("video"), submenu=True),
            ],
        ),
        Section(
            "Gemini Notebook + LLM",
            [
                Item("13", "Giải đề y khoa — 5 bước (NotebookLM + LLM)", action=run_exam_solver),
                Item(
                    "14",
                    "Promt chatGPT chỉnh văn phong",
                    action=lambda: exec_uv("src/ingest/prompt_van_phong.py"),
                ),
                Item("15", "Xử lý bệnh án bệnh viện", action=run_benh_an_sv),
            ],
        ),
        Section(
            "ĐỒNG BỘ & TIỆN ÍCH",
            [
                Item("16", "Obsidian: đồng bộ vào vault", action=obsidian_menu, submenu=True),
                Item("17", "Đặt ID notebook", action=set_id, submenu=True),
                Item("18", "Kiểm tra trạng thái", action=status),
                Item("19", "Mở thư mục", action=open_menu, submenu=True),
                Item("20", "Sửa thư mục Input/Output", action=dir_menu, submenu=True),
            ],
        ),
    ]
    dev_section = None
    if full_menu:
        dev_section = Section(
            "Developing",
            [
                Item(
                    "21",
                    "Biên tập văn phong (lớp viết lại bài giảng)",
                    note="Developing",
                    action=lambda: exec_uv("src/menus/menu_bien_tap.py"),
                    submenu=True,
                ),
                Item(
                    "22",
                    "Tạo bộ câu hỏi theo chủ đề",
                    note="Developing",
                    action=lambda: exec_uv(
                        "src/llm/cau_hoi_llm.py",
                        child_env={"DOCMINT_MENU_PARENT": "1"},
                    ),
                ),
            ],
        )
    all_sections = sections + ([dev_section] if dev_section else [])
    handlers = ui.menu_actions(all_sections)
    submenu_keys = {
        item.key for section in all_sections for item in section.items if item.submenu
    }
    last_key = max(int(key) for key in handlers)

    while True:
        clear()
        has_login = (Path.home() / ".notebooklm").exists()
        blocks = [
            *sections,
            ui.StatusBlock(
                "Trạng thái",
                [
                    ("Obsidian", onoff(S["obs"])),
                    ("uv", yn(UV)),
                    ("OCR", yn(ocr_ready())),
                    ("Đăng nhập", yn(has_login)),
                    ("Gemini", yn(has_key())),
                ],
            ),
            *([dev_section] if dev_section else []),
        ]
        ui.render_menu(
            "BỘ CÔNG CỤ NOTEBOOKLM",
            blocks,
            hero=True,
            env=pretty,
            side_info=[
                ("Notebook ID", get_id() or "(chưa đặt)"),
                ("Notebook", common.get_notebook_name()),
            ],
            back="Thoát",
            quit_word="thoát",
        )
        ch = ui.choice(f"0-{last_key}")
        if ch in ("0", "q"):
            print()
            return
        if ch in handlers:
            ui.run_action(
                handlers[ch],
                after=common.wait_for_menu,
                pause_on_success=ch not in submenu_keys,
            )


if __name__ == "__main__":
    try:
        main_menu()
    except KeyboardInterrupt:
        print()
