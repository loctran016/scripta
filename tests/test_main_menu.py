import os
import re
import select
import signal
import subprocess
import sys
import time

import pytest

import menu
from src.core import ui


def _kill_test_group(pgid):
    if pgid is None or pgid == os.getpgrp():
        return
    try:
        os.killpg(pgid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def _show_menu(monkeypatch, *, full=False, choices=("0",), sections_seen=None):
    rendered = []
    choice_iter = iter(choices)
    monkeypatch.setattr(menu, "clear", lambda: None)

    def render(_title, sections, **_kw):
        if sections_seen is not None:
            sections_seen.extend(sections)
        rendered.extend(
            f"{item.key}|{item.label}"
            + (f"|{item.note}" if item.note else "")
            for section in sections
            if isinstance(section, menu.ui.Section)
            for item in section.items
        )

    monkeypatch.setattr(menu.ui, "render_menu", render)
    monkeypatch.setattr(menu.ui, "choice", lambda *_args: next(choice_iter))
    monkeypatch.setattr(menu.common, "get_notebook_name", lambda: "notebook")
    monkeypatch.setattr(menu.common, "wait_for_menu", lambda: None)
    monkeypatch.setattr(
        sys,
        "argv",
        ["menu.py"] + (["--full"] if full else []),
    )
    menu.main_menu()
    return rendered


def test_main_menu_hides_developing_and_renumbers_regular_items(monkeypatch):
    items = _show_menu(monkeypatch)

    assert "13|Giải đề y khoa — 5 bước (NotebookLM + LLM)" in items
    assert "14|Promt chatGPT chỉnh văn phong" in items
    assert "20|Sửa thư mục Input/Output" in items
    assert not any("Developing" in item for item in items)
    assert not any(item.startswith(("21|", "22|")) for item in items)


def test_main_menu_full_moves_developing_items_to_highest_numbers(monkeypatch):
    sections = []
    items = _show_menu(monkeypatch, full=True, sections_seen=sections)

    assert items.index("20|Sửa thư mục Input/Output") < items.index(
        "21|Biên tập văn phong (lớp viết lại bài giảng)|Developing"
    )
    assert (
        items.index("21|Biên tập văn phong (lớp viết lại bài giảng)|Developing") + 1
        == items.index("22|Tạo bộ câu hỏi theo chủ đề|Developing")
    )
    assert len([s for s in sections if isinstance(s, menu.ui.Section)]) == 5
    assert items[-2:] == [
        "21|Biên tập văn phong (lớp viết lại bài giảng)|Developing",
        "22|Tạo bộ câu hỏi theo chủ đề|Developing",
    ]


def _set_dir_config(monkeypatch, tmp_path, key, value):
    config_file = tmp_path / "config" / "dir.txt"
    monkeypatch.setattr(menu.common, "DIR_CONFIG_FILE", config_file)
    menu.common.write_dir_config(key, str(value))
    return config_file


def test_run_exam_solver_uses_configured_default_and_passes_in(monkeypatch, tmp_path):
    exam_dir = tmp_path / "configured exams"
    exam_dir.mkdir()
    _set_dir_config(monkeypatch, tmp_path, "giai_de_input", exam_dir)
    monkeypatch.setattr(menu, "clear", lambda: None)
    monkeypatch.setattr(menu, "_can_prompt_for_exam_input", lambda: True)
    sleep_calls = []
    monkeypatch.setattr(menu.time, "sleep", lambda duration: sleep_calls.append(duration))
    prompt_calls = []
    monkeypatch.setattr(
        menu.common,
        "prompt_dropped_paths",
        lambda *args: prompt_calls.append(args) or None,
    )
    calls = []
    monkeypatch.setattr(menu, "exec_uv", lambda *args: calls.append(args) or 0)

    assert menu.run_exam_solver() == 0
    assert str(exam_dir) in prompt_calls[0][-1]
    assert calls == [("-m", "src.llm.exam_solver", "--in", str(exam_dir))]
    assert sleep_calls == [0.15]


def test_run_exam_solver_passes_selected_paths_and_stops_on_all_invalid(monkeypatch, tmp_path):
    first = tmp_path / "first exams"
    second = tmp_path / "second exams"
    first.mkdir()
    second.mkdir()
    monkeypatch.setattr(menu, "clear", lambda: None)
    monkeypatch.setattr(menu, "_can_prompt_for_exam_input", lambda: True)
    monkeypatch.setattr(menu.common, "resolve_inputs", lambda *args: ([tmp_path / "default"], True))
    selected = iter([[first, second], []])
    monkeypatch.setattr(menu.common, "prompt_dropped_paths", lambda *args: next(selected))
    calls = []
    monkeypatch.setattr(menu, "exec_uv", lambda *args: calls.append(args) or 0)

    assert menu.run_exam_solver() == 0
    assert calls.pop() == (
        "-m", "src.llm.exam_solver", "--in", str(first), str(second)
    )
    assert menu.run_exam_solver() == 1
    assert calls == []


def test_run_exam_solver_missing_default_does_not_create_workspace_path(monkeypatch, tmp_path):
    missing = tmp_path / "missing exams"
    _set_dir_config(monkeypatch, tmp_path, "giai_de_input", missing)
    monkeypatch.setattr(menu, "clear", lambda: None)
    monkeypatch.setattr(menu, "_can_prompt_for_exam_input", lambda: False)
    run = []
    monkeypatch.setattr(menu, "exec_uv", lambda *args: run.append(args) or 0)

    assert menu.run_exam_solver() == 1
    assert run == []
    assert not missing.exists()


def test_dir_menu_invalid_input_keeps_existing_config(monkeypatch, tmp_path):
    _set_dir_config(monkeypatch, tmp_path, "giai_de_input", tmp_path / "existing")
    monkeypatch.setattr(menu, "clear", lambda: None)
    monkeypatch.setattr(menu.ui, "render_menu", lambda *args, **kwargs: None)
    monkeypatch.setattr(menu, "pause", lambda: None)
    answers = iter(["3", "", "0"])
    monkeypatch.setattr(menu, "ask", lambda *args: next(answers))
    monkeypatch.setattr(menu.common, "prompt_dropped_paths", lambda *args: [])

    menu.dir_menu()

    assert menu.common.read_dir_config()["giai_de_input"] == str(tmp_path / "existing")


def test_dir_menu_enter_clears_input_override_to_default(monkeypatch, tmp_path):
    _set_dir_config(monkeypatch, tmp_path, "giai_de_input", tmp_path / "existing")
    monkeypatch.setattr(menu, "clear", lambda: None)
    monkeypatch.setattr(menu.ui, "render_menu", lambda *args, **kwargs: None)
    monkeypatch.setattr(menu, "pause", lambda: None)
    answers = iter(["3", "", "0"])
    monkeypatch.setattr(menu, "ask", lambda *args: next(answers))
    monkeypatch.setattr(menu.common, "prompt_dropped_paths", lambda *args: None)

    menu.dir_menu()

    assert menu.common.read_dir_config()["giai_de_input"] == ""


def test_prompt_menu_item_runs_prompt_script(monkeypatch):
    calls = []
    monkeypatch.setattr(menu, "exec_uv", lambda *args, **kwargs: calls.append(args))
    _show_menu(monkeypatch, choices=("14", "0"))

    assert calls == [("src/ingest/prompt_van_phong.py",)]


@pytest.mark.parametrize(
    ("returncode", "uv_available"),
    [(0, True), (130, True), (1, True), (1, False)],
)
def test_question_script_delegates_one_pause_to_main_menu(
    monkeypatch, returncode, uv_available
):
    waits = []
    calls = []
    answers = iter(["22", "0"])
    parent_env_before = os.environ.get("DOCMINT_MENU_PARENT")

    monkeypatch.setattr(menu, "clear", lambda: None)
    monkeypatch.setattr(menu.ui, "render_menu", lambda *a, **k: None)
    monkeypatch.setattr(menu.ui, "choice", lambda *a: next(answers))
    monkeypatch.setattr(menu.common, "get_notebook_name", lambda: "notebook")
    monkeypatch.setattr(menu.common, "wait_for_menu", lambda: waits.append(1))
    monkeypatch.setattr(menu, "need_uv", lambda: uv_available)
    monkeypatch.setattr(menu.ui, "error", lambda *a, **k: None)
    monkeypatch.setattr(
        menu,
        "run",
        lambda cmd, **kwargs: calls.append((cmd, kwargs)) or returncode,
    )
    monkeypatch.setattr(sys, "argv", ["menu.py", "--full"])

    menu.main_menu()

    assert waits == [1]
    if uv_available:
        assert calls[0][0][-1] == "src/llm/cau_hoi_llm.py"
        assert calls[0][1]["child_env"] == {"DOCMINT_MENU_PARENT": "1"}
    else:
        assert calls == []
    assert os.environ.get("DOCMINT_MENU_PARENT") == parent_env_before


def test_run_passes_child_environment_without_mutating_parent(monkeypatch):
    captured = {}
    parent_env_before = os.environ.get("DOCMINT_MENU_PARENT")

    def fake_run_posix(command, env):
        captured["command"] = command
        captured["env"] = env
        return 0

    monkeypatch.setattr(menu, "IS_WIN", False)
    monkeypatch.setattr(menu, "_run_posix", fake_run_posix)

    rc = menu.run(
        ["example-command"],
        show=False,
        child_env={"DOCMINT_MENU_PARENT": "1"},
    )

    assert rc == 0
    assert captured["env"]["DOCMINT_MENU_PARENT"] == "1"
    assert os.environ.get("DOCMINT_MENU_PARENT") == parent_env_before


def test_ui_ask_preserves_prompt_normalizes_nfc_and_filters_surrogates(monkeypatch):
    prompts = []

    def fake_input(prompt):
        prompts.append(prompt)
        return "A\u0301 test \udcc4\udc90 \ud800\udbff\udc00\udcff\udfff"

    monkeypatch.setattr("builtins.input", fake_input)

    answer = ui.ask("Nhập [SGK]: ")

    assert prompts == ["Nhập [SGK]: "]
    assert answer == "Á test Đ"


def test_ui_error_and_warning_keep_marks_without_color_or_markup(monkeypatch):
    from io import StringIO

    from rich.console import Console

    monkeypatch.setenv("NO_COLOR", "1")
    output = StringIO()
    monkeypatch.setattr(
        ui,
        "console",
        Console(
            file=output,
            force_terminal=True,
            color_system=None,
            no_color=True,
            theme=ui.THEME,
            highlight=False,
        ),
    )

    ui.error("Lỗi [bold red] [SGK]", "đường dẫn [1]")
    ui.warn("Tiếp tục với [y/N]?")

    rendered = output.getvalue()
    assert "[LỖI]" in rendered
    assert "[CẢNH BÁO]" in rendered
    assert "[bold red]" in rendered
    assert "[SGK]" in rendered
    assert "[1]" in rendered
    assert "[y/N]" in rendered
    assert "\x1b[" not in rendered


def test_run_action_pauses_once_then_propagates_keyboard_interrupt():
    waits = []

    def interrupted_action():
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        ui.run_action(interrupted_action, after=lambda: waits.append(1))

    assert waits == [1]


def test_submenu_exit_returns_without_extra_enter(monkeypatch):
    waits = []
    monkeypatch.setattr(menu, "clear", lambda: None)
    monkeypatch.setattr(menu.ui, "render_menu", lambda *a, **k: None)
    answers = iter(["6", "0"])
    monkeypatch.setattr(menu.ui, "choice", lambda *a: next(answers))
    monkeypatch.setattr(menu.common, "get_notebook_name", lambda: "notebook")
    monkeypatch.setattr(menu, "exec_uv", lambda *a, **k: 0)
    monkeypatch.setattr(menu.common, "wait_for_menu", lambda: waits.append(1))

    menu.main_menu()

    assert waits == []


def test_submenu_failure_waits_once(monkeypatch):
    waits = []
    monkeypatch.setattr(menu, "clear", lambda: None)
    monkeypatch.setattr(menu.ui, "render_menu", lambda *a, **k: None)
    answers = iter(["6", "0"])
    monkeypatch.setattr(menu.ui, "choice", lambda *a: next(answers))
    monkeypatch.setattr(menu.common, "get_notebook_name", lambda: "notebook")
    monkeypatch.setattr(menu, "exec_uv", lambda *a, **k: 1)
    monkeypatch.setattr(menu.common, "wait_for_menu", lambda: waits.append(1))

    menu.main_menu()

    assert len(waits) == 1


def test_leaf_item_waits_exactly_once(monkeypatch):
    waits = []
    monkeypatch.setattr(menu, "clear", lambda: None)
    monkeypatch.setattr(menu.ui, "render_menu", lambda *a, **k: None)
    answers = iter(["18", "0"])
    monkeypatch.setattr(menu.ui, "choice", lambda *a: next(answers))
    monkeypatch.setattr(menu.common, "get_notebook_name", lambda: "notebook")
    monkeypatch.setattr(menu, "status", lambda: None)
    monkeypatch.setattr(menu.common, "wait_for_menu", lambda: waits.append(1))

    menu.main_menu()

    assert len(waits) == 1


def test_run_missing_command_keeps_vietnamese_error_in_tty(monkeypatch):
    messages = []
    monkeypatch.setattr(menu.os, "isatty", lambda _fd: True)
    monkeypatch.setattr(menu.os, "tcgetpgrp", lambda _fd: os.getpgrp())
    monkeypatch.setattr(
        menu.ui,
        "error",
        lambda *parts, **_kwargs: messages.append(parts),
    )

    rc = menu.run(["docmint-command-that-does-not-exist"], show=False)

    assert rc == 127
    assert messages == [("Không tìm thấy lệnh: docmint-command-that-does-not-exist",)]


def test_run_ctrl_c_stops_grandchild_and_restores_terminal():
    if sys.platform == "win32":
        import pytest

        pytest.skip("PTY Ctrl+C coverage requires POSIX")
    import pty

    grandchild = (
        "import signal, time; "
        "signal.signal(signal.SIGINT, signal.SIG_IGN); "
        "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        "print('GRANDCHILD_READY', flush=True); time.sleep(60)"
    )
    child = (
        "import os, subprocess, sys; "
        "print(f'COMMAND_PGID={os.getpgrp()}', flush=True); "
        f"p = subprocess.Popen([sys.executable, '-u', '-c', {grandchild!r}]); "
        "print(f'GRANDCHILD_PID={p.pid} PGID={os.getpgrp()}', flush=True); "
        "input('PROMPT> '); input('READY> ')"
    )
    driver = (
        "import os, sys; assert os.getpid() == os.getpgrp(); "
        f"sys.path.insert(0, {str(menu.common.REPO_ROOT)!r}); "
        "import menu; "
        f"rc = menu.run([sys.executable, '-u', '-c', {child!r}], show=False); "
        "print(f'RETURNED {rc}', flush=True); "
        "print('MENU_PROMPT>', flush=True); "
        "print('MENU_GOT:' + input(), flush=True)"
    )
    pid, master_fd = pty.fork()
    if pid == 0:
        os.chdir(menu.common.REPO_ROOT)
        os.execv(sys.executable, [sys.executable, "-c", driver])

    output = bytearray()

    def read_until(marker, timeout=8):
        deadline = time.monotonic() + timeout
        while marker not in output and time.monotonic() < deadline:
            ready, _, _ = select.select([master_fd], [], [], 0.1)
            if ready:
                try:
                    output.extend(os.read(master_fd, 4096))
                except OSError:
                    break
        assert marker in output, output.decode(errors="replace")

    grandchild_pid = None
    group_id = None
    finished = False
    try:
        read_until(b"GRANDCHILD_READY")
        read_until(b"PROMPT> ")
        pid_match = re.search(rb"GRANDCHILD_PID=(\d+)", output)
        assert pid_match, output.decode(errors="replace")
        grandchild_pid = int(pid_match.group(1))
        group_match = re.search(rb"PGID=(\d+)", output)
        assert group_match, output.decode(errors="replace")
        group_id = int(group_match.group(1))
        os.write(master_fd, b"interactive-input\n")
        read_until(b"READY> ")

        os.write(master_fd, b"\x03")
        time.sleep(0.25)
        os.write(master_fd, b"\x03")
        read_until(b"RETURNED 130", timeout=8)
        read_until(b"MENU_PROMPT>")
        os.write(master_fd, b"menu-recovered\n")
        read_until(b"MENU_GOT:menu-recovered")

        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            try:
                state = subprocess.run(
                    ["ps", "-o", "stat=", "-p", str(grandchild_pid)],
                    capture_output=True,
                    text=True,
                    timeout=2,
                ).stdout.strip()
            except (FileNotFoundError, subprocess.TimeoutExpired):
                state = ""
            if not state or state.startswith("Z"):
                break
            time.sleep(0.05)
        assert not state or state.startswith("Z"), f"grandchild still running: {state}"
        finished = True
    finally:
        if not finished:
            try:
                os.write(master_fd, b"\x03")
            except OSError:
                pass
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            child_reaped, _ = os.waitpid(pid, os.WNOHANG)
            if child_reaped:
                break
            time.sleep(0.05)
        else:
            os.killpg(pid, signal.SIGKILL)
            os.waitpid(pid, 0)
        if not finished:
            if group_id is None:
                group_match = re.search(rb"PGID=(\d+)", output)
                group_id = int(group_match.group(1)) if group_match else None
            _kill_test_group(group_id)
        os.close(master_fd)


def test_run_ctrl_c_immediately_after_terminal_handoff():
    if sys.platform == "win32":
        import pytest

        pytest.skip("PTY Ctrl+C coverage requires POSIX")
    import pty

    command = "print('COMMAND_STARTED', flush=True)"
    driver = (
        "import os, signal, sys\n"
        f"sys.path.insert(0, {str(menu.common.REPO_ROOT)!r})\n"
        "import menu\n"
        "set_foreground = menu._set_foreground\n"
        "def interrupt_now(fd, pgid):\n"
        "    set_foreground(fd, pgid)\n"
        "    print(f'COMMAND_PGID={pgid}', flush=True)\n"
        "    os.killpg(pgid, signal.SIGINT)\n"
        "menu._set_foreground = interrupt_now\n"
        f"rc = menu.run([sys.executable, '-u', '-c', {command!r}], show=False)\n"
        "print(f'RETURNED {rc}', flush=True)\n"
        "print('MENU_PROMPT>', flush=True)\n"
        "print('MENU_GOT:' + input(), flush=True)\n"
    )
    pid, master_fd = pty.fork()
    if pid == 0:
        os.chdir(menu.common.REPO_ROOT)
        os.execv(sys.executable, [sys.executable, "-c", driver])

    output = bytearray()

    def read_until(marker, timeout=8):
        deadline = time.monotonic() + timeout
        while marker not in output and time.monotonic() < deadline:
            ready, _, _ = select.select([master_fd], [], [], 0.1)
            if ready:
                try:
                    output.extend(os.read(master_fd, 4096))
                except OSError:
                    break
        assert marker in output, output.decode(errors="replace")

    finished = False
    group_id = None
    try:
        read_until(b"RETURNED 130")
        group_match = re.search(rb"COMMAND_PGID=(\d+)", output)
        group_id = int(group_match.group(1)) if group_match else None
        assert b"COMMAND_STARTED" not in output
        read_until(b"MENU_PROMPT>")
        os.write(master_fd, b"menu-recovered\n")
        read_until(b"MENU_GOT:menu-recovered")
        finished = True
    finally:
        if not finished:
            try:
                os.write(master_fd, b"\x03")
            except OSError:
                pass
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            done, _ = os.waitpid(pid, os.WNOHANG)
            if done:
                break
            time.sleep(0.05)
        else:
            os.killpg(pid, signal.SIGKILL)
            os.waitpid(pid, 0)
        if not finished:
            if group_id is None:
                group_match = re.search(rb"COMMAND_PGID=(\d+)", output)
                group_id = int(group_match.group(1)) if group_match else None
            _kill_test_group(group_id)
        os.close(master_fd)


def test_run_ctrl_c_from_non_tty_parent_stops_process_group():
    if sys.platform == "win32":
        import pytest

        pytest.skip("POSIX process-group coverage")

    grandchild = (
        "import signal, time; "
        "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        "print('GRANDCHILD_READY', flush=True); time.sleep(60)"
    )
    child = (
        "import os, subprocess, sys, time; "
        "print(f'COMMAND_PGID={os.getpgrp()}', flush=True); "
        f"p = subprocess.Popen([sys.executable, '-u', '-c', {grandchild!r}]); "
        "print(f'GRANDCHILD_PID={p.pid} PGID={os.getpgrp()}', flush=True); time.sleep(60)"
    )
    driver = (
        f"import sys; sys.path.insert(0, {str(menu.common.REPO_ROOT)!r}); "
        "import menu; "
        f"rc = menu.run([sys.executable, '-u', '-c', {child!r}], show=False); "
        "print(f'RETURNED {rc}', flush=True)"
    )
    proc = subprocess.Popen(
        [sys.executable, "-u", "-c", driver],
        cwd=menu.common.REPO_ROOT,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    output = bytearray()
    grandchild_pid = None
    group_id = None
    finished = False

    def read_until(marker, timeout=8):
        deadline = time.monotonic() + timeout
        while marker not in output and time.monotonic() < deadline:
            ready, _, _ = select.select([proc.stdout], [], [], 0.1)
            if ready:
                output.extend(os.read(proc.stdout.fileno(), 4096))
        assert marker in output, output.decode(errors="replace")

    try:
        read_until(b"GRANDCHILD_READY")
        read_until(b"GRANDCHILD_PID=")
        pid_match = re.search(rb"GRANDCHILD_PID=(\d+)", output)
        assert pid_match, output.decode(errors="replace")
        grandchild_pid = int(pid_match.group(1))
        group_match = re.search(rb"COMMAND_PGID=(\d+)", output)
        assert group_match, output.decode(errors="replace")
        group_id = int(group_match.group(1))
        os.kill(proc.pid, signal.SIGINT)
        read_until(b"RETURNED 130")

        try:
            state = subprocess.run(
                ["ps", "-o", "stat=", "-p", str(grandchild_pid)],
                capture_output=True,
                text=True,
                timeout=2,
            ).stdout.strip()
        except (FileNotFoundError, subprocess.TimeoutExpired):
            state = ""
        assert not state or state.startswith("Z"), f"grandchild still running: {state}"
        finished = True
    finally:
        if proc.poll() is None:
            proc.send_signal(signal.SIGINT)
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        if not finished:
            if group_id is None:
                group_match = re.search(rb"COMMAND_PGID=(\d+)", output)
                group_id = int(group_match.group(1)) if group_match else None
            _kill_test_group(group_id)
        proc.stdout.close()
        proc.stdin.close()


def test_run_nested_tty_command_restores_outer_terminal():
    if sys.platform == "win32":
        import pytest

        pytest.skip("PTY terminal-group coverage requires POSIX")
    import pty

    nested = (
        "import os; print(f'NESTED_COMMAND_PID={os.getpid()}', flush=True); "
        "print(f'NESTED_PGID={os.getpgrp()}', flush=True); "
        "print('NESTED_PROMPT>', flush=True); "
        "print('NESTED_GOT:' + input(), flush=True)"
    )
    outer = (
        "import sys, menu; "
        f"rc = menu.run([sys.executable, '-u', '-c', {nested!r}], show=False); "
        "print(f'INNER_RC={rc}', flush=True); "
        "print('OUTER_PROMPT>', flush=True); "
        "print('OUTER_GOT:' + input(), flush=True)"
    )
    driver = (
        f"import sys; sys.path.insert(0, {str(menu.common.REPO_ROOT)!r}); "
        "import menu; "
        f"rc = menu.run([sys.executable, '-u', '-c', {outer!r}], show=False); "
        "print(f'OUTER_RC={rc}', flush=True)"
    )
    pid, master_fd = pty.fork()
    if pid == 0:
        os.chdir(menu.common.REPO_ROOT)
        os.execv(sys.executable, [sys.executable, "-c", driver])

    output = bytearray()

    def read_until(marker, timeout=8):
        deadline = time.monotonic() + timeout
        while marker not in output and time.monotonic() < deadline:
            ready, _, _ = select.select([master_fd], [], [], 0.1)
            if ready:
                try:
                    output.extend(os.read(master_fd, 4096))
                except OSError:
                    break
        assert marker in output, output.decode(errors="replace")

    nested_pid = None
    nested_pgid = None
    finished = False
    try:
        read_until(b"NESTED_PROMPT>")
        pid_match = re.search(rb"NESTED_COMMAND_PID=(\d+)", output)
        assert pid_match, output.decode(errors="replace")
        nested_pid = int(pid_match.group(1))
        pgid_match = re.search(rb"NESTED_PGID=(\d+)", output)
        assert pgid_match, output.decode(errors="replace")
        nested_pgid = int(pgid_match.group(1))
        os.write(master_fd, b"nested-input\n")
        read_until(b"OUTER_PROMPT>")
        os.write(master_fd, b"outer-input\n")
        read_until(b"OUTER_GOT:outer-input")
        read_until(b"OUTER_RC=0")
        finished = True
    finally:
        if not finished:
            try:
                os.write(master_fd, b"\x03")
            except OSError:
                pass
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            done, _ = os.waitpid(pid, os.WNOHANG)
            if done:
                break
            time.sleep(0.05)
        else:
            os.killpg(pid, signal.SIGKILL)
            os.waitpid(pid, 0)
        if not finished:
            if nested_pgid is None:
                pgid_match = re.search(rb"NESTED_PGID=(\d+)", output)
                nested_pgid = int(pgid_match.group(1)) if pgid_match else None
            _kill_test_group(nested_pgid)
        os.close(master_fd)


# ------------------------------------------------------------------ bậc bố cục T0..T3
MENU_SIZES = [
    (100, 24),
    (100, 30),
    (100, 36),
    (100, 44),
    (120, 24),
    (120, 30),
    (120, 36),
    (120, 44),
]


def _render_menu_screen(monkeypatch, render, width, height, *, full=False):
    """Vẽ menu thật vào Console giả cố định kích thước; trả về (bản in, bậc đã chọn)."""
    from io import StringIO

    from rich.console import Console

    output = StringIO()
    monkeypatch.setattr(
        ui,
        "console",
        Console(
            theme=ui.THEME,
            width=width,
            height=height,
            file=output,
            color_system=None,
            force_terminal=False,
            legacy_windows=False,
        ),
    )
    monkeypatch.setattr(ui, "choice", lambda *_args, **_kwargs: "0")
    monkeypatch.setattr(menu, "clear", lambda: None)
    monkeypatch.setattr(menu.common, "get_notebook_name", lambda: "notebook")
    tiers = []
    real_render_menu = ui.render_menu

    def spy(*args, **kwargs):
        tier = real_render_menu(*args, **kwargs)
        tiers.append(tier)
        return tier

    monkeypatch.setattr(ui, "render_menu", spy)
    argv = sys.argv
    sys.argv = ["menu.py"] + (["--full"] if full else [])
    try:
        render()
    finally:
        sys.argv = argv
    assert tiers, "menu không vẽ lần nào"
    return output.getvalue(), tiers[0]


def _interior_bar_rows(lines):
    rows = {}
    for y, line in enumerate(lines):
        bars = [x for x, char in enumerate(line) if char == "│"]
        for x in bars[1:-1]:
            rows.setdefault(x, []).append(y)
    return rows


def _divider_x(lines):
    candidates = {x: ys for x, ys in _interior_bar_rows(lines).items() if len(ys) >= 5}
    assert candidates, "không thấy vạch dọc giữa hai cột"
    x = max(candidates, key=lambda column: len(candidates[column]))
    ys = candidates[x]
    assert ys == list(range(ys[0], ys[-1] + 1)), "vạch dọc bị đứt"
    return x


def _number_ends(lines, x, start, end, *, right):
    ends = []
    for row in range(start, end + 1):
        line = lines[row]
        text = line[x + 1 : -1] if right else line[1:x]
        match = re.match(r" *(\d+) +[^ ]", text)
        if match:
            ends.append(match.end(1))
    return ends

def _assert_menu_frame(output):
    lines = output.splitlines()
    assert output.count("╭") == 1
    assert output.count("╮") == 1
    assert output.count("╰") == 1
    assert output.count("╯") == 1
    x = _divider_x(lines)
    rows = _interior_bar_rows(lines)[x]
    left_ends = _number_ends(lines, x, rows[0], rows[-1], right=False)
    right_ends = _number_ends(lines, x, rows[0], rows[-1], right=True)
    assert left_ends and right_ends
    assert len(set(left_ends)) == 1, left_ends
    assert len(set(right_ends)) == 1, right_ends
    return lines, x


def _column_end_gap(lines, x):
    rows = _interior_bar_rows(lines)[x]
    last_left = max(row for row in rows if lines[row][1:x].strip())
    last_right = max(row for row in rows if lines[row][x + 1 : -1].strip())
    return abs(last_left - last_right)


def test_choose_tier_picks_airest_fitting_layout():
    heights = {"T0": 40, "T1": 34, "T2": 28, "T3": 24}

    assert ui.choose_tier(heights, 42) == "T0"
    assert ui.choose_tier(heights, 40) == "T1"
    assert ui.choose_tier(heights, 35) == "T2"
    assert ui.choose_tier(heights, 29) == "T3"
    assert ui.choose_tier(heights, 25) == "T3"  # không bậc nào vừa -> gọn nhất
    assert ui.choose_tier(heights, None) == "T1"  # không có chiều cao
    assert ui.choose_tier(heights, 0) == "T1"


def test_compact_logo_rows_share_one_width():
    assert [len(line) for line in ui.LOGO_COMPACT_LINES] == [19, 19, 19]


@pytest.mark.parametrize("width,height", MENU_SIZES)
@pytest.mark.parametrize("full", [False, True], ids=["menu", "full"])
def test_main_menu_layout_adapts_to_terminal_height(monkeypatch, width, height, full):
    output, tier = _render_menu_screen(monkeypatch, menu.main_menu, width, height, full=full)
    lines, divider = _assert_menu_frame(output)

    assert "Tổng quan" not in output
    if height == 44 and not full:
        assert tier == "T0"
    if tier != ui.TIERS[-1].name:
        assert len(lines) + 2 <= height
    if width >= 120 and not full:
        assert _column_end_gap(lines, divider) <= 2


@pytest.mark.parametrize("width", [100, 120])
@pytest.mark.parametrize("full", [False, True], ids=["menu", "full"])
def test_main_menu_gets_airier_as_terminal_grows(monkeypatch, width, full):
    names = [tier.name for tier in ui.TIERS]
    ranks = []
    for height in (24, 30, 36, 44):
        _, tier = _render_menu_screen(monkeypatch, menu.main_menu, width, height, full=full)
        ranks.append(names.index(tier))

    assert ranks == sorted(ranks, reverse=True)
    if not full:
        assert ranks[-1] == 0


@pytest.mark.parametrize("width,height", MENU_SIZES)
@pytest.mark.parametrize("screen", ["md", "nguon_gv"])
def test_submenu_layout_adapts_to_terminal_height(monkeypatch, width, height, screen):
    if screen == "md":
        render = menu.md_menu
    else:
        from src.menus import menu_nguon_gv

        render = menu_nguon_gv.main_menu

    output, tier = _render_menu_screen(monkeypatch, render, width, height)
    lines, _ = _assert_menu_frame(output)

    assert "Tổng quan" not in output
    assert "✦ SCRIPTA › " in output
    if tier != ui.TIERS[-1].name:
        assert len(lines) + 2 <= height
