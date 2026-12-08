"""Chọn hệ giải đề mới hoặc hệ legacy qua --legacy."""

import runpy
import sys


def main() -> None:
    if "--legacy" in sys.argv[1:]:
        sys.argv = [sys.argv[0], *(arg for arg in sys.argv[1:] if arg != "--legacy")]
        runpy.run_module("src.llm.exam_solver", run_name="__main__", alter_sys=True)
    else:
        from .cli import main as run_new

        raise SystemExit(run_new())


if __name__ == "__main__":
    main()
