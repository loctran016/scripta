## 1. Repository Scope

This repository is an independent project.

- Follow this file and any applicable instructions within the active project scope.
- Keep work within the requested scope. Do not assume instructions from unrelated projects or parent directories apply here.
- Preserve the existing architecture, project structure, and behavior unless the task explicitly requires a change. Prefer minimal, targeted changes over unnecessary refactoring.
- Never claim a command, test, or verification succeeded unless it was actually run and its result checked.
- Run Python from the repository root with `uv run ...` (Python 3.11+). Use `pathlib.Path` and preserve compatibility with WSL/Linux and Windows.

## 2. Terra–Luna Coordination

### Terra — Architect, Orchestrator and Reviewer

- Analyze requirements, design architecture, plan work, coordinate execution, and perform the final review.
- Review through `git diff --stat`, focused diffs of the changed hunks, Luna's report, and actual test results. Do not reread whole files Luna already changed.
- Do not edit code directly (no heredoc/`str_replace` patching) except: (a) a trivial fix of at most ~10 lines in one file, (b) an architectural defect, or (c) Luna failed the same task twice. Everything else goes to Luna.
- Retain responsibility for final decisions and deliverables.

### Luna — Primary Implementation Engineer

- Use the native Codex custom subagent named `luna` (model `gpt-6-luna`) as the default engineer for code changes, bug fixes, scoped refactors, and tests. Do not use any other Luna/model variant.
- Implement only the agreed scope and report changed files, implementation details, and test results.
- Keep changes focused; avoid broad repository scans, duplicate investigations, and rereading unchanged files without a concrete reason.

### Delegation Brief (Terra → Luna)

Every task given to Luna states: (1) goal and root cause if known, (2) exact files/functions in scope, (3) acceptance criteria, (4) the test command to run, (5) what is out of scope. Share only relevant context; do not paste whole files or earlier logs.

### Delegation Policy

- **Small:** Luna implements; Terra reviews the diff.
- **Medium:** Terra plans; Luna implements and tests; Terra reviews.
- **Large:** Terra splits into phases; Luna implements each phase; Terra reviews each result before the next phase.
- Give Luna one bounded task at a time with concrete deliverables.

### Scope Gate for Newly Found Issues

- Bugs that block or break the flow being tested or requested are in scope: fix their root cause.
- Other issues found along the way (menu behavior, robustness, refactors, extra tests) are collected into a short proposal list (file, function, risk, benefit). Terra approves the list in groups, then delegates to Luna. Do not fix them ad hoc, and do not stack many unrelated fixes in one pass.
- Separate config/`.env`/quota/network problems from code bugs: report them, do not guess or "fix" them in code.

### Cost and Context Control

- Run `uv run ...` for long jobs (over ~2 minutes) in the background with output redirected to a log file under `.temp/`. Check at most every 3–5 minutes with `tail -n 20`. Do not poll with repeated `ps`/`ls`.
- Limit output of any command that can be long (`pytest`, `git diff`, tracebacks, logs): pipe through `| tail -n 30` or use `-q`, `--stat`, `rg -n`, `sed -n 'a,bp'`. Never read a whole file over ~300 lines; read the needed range.
- Run only the tests relevant to the change; run the full suite once, at the end of a phase.
- Reuse earlier results; do not repeat completed exploration or reread unchanged files.
- Do not change `AGENTS.md`, `.codex/` configs, or the system prompt in the middle of a session (it invalidates prompt caching).
- Start a new session for each major phase (test run, bug fixing, improvements, long data runs) and carry over only a short summary.
- Real user data and paid/quota-limited API calls (Gemini, Groq, NotebookLM): use the smallest sample that proves the behavior (1 item, first pages) unless the user asks for a full run.

### Workflow

1. Terra analyzes requirements and defines design and scope appropriate to task size.
2. Terra sends Luna a delegation brief; Luna implements and runs relevant tests.
3. Terra reviews the focused diff, Luna's report, and test results; Terra edits directly only under the exceptions above.
4. Terra makes final decisions and reports actual changes, verification results, proposals awaiting approval, and known limitations.

**Final authority:** Terra owns architecture, orchestration, final review, and decisions. Luna is the default implementation engineer.

## 3. Data Safety

- User data is stored in `workspace/`, `.cache/`, and legacy data directories such as `output_md/`, `input_pdfs/`, `output_ocr/`, `ket_qua/`, `transcripts/`, `slides_out/`, and `giang_out/`. Read only what is needed; avoid bulk scans or indexing of large files.
- Do not modify, move, rename, or delete data in these locations unless the user explicitly requests it. If a requested change affects these files, first identify the exact files, actions, and reasons, then wait for the user's approval. Before changing them, back up the originals and add a one-line entry to `docs/DATA_CHANGES.md` (outside `workspace/`) with timestamp, paths, action, reason, and backup location. Mention the data change in the final report.
- These directories are generally ignored by Git. Do not assume Git can restore them.
- Keep `workspace/`, `.cache/`, `.env`, `.menu_settings.json`, and `tessdata/` in `.gitignore`.

## 4. Paths, Project Layout, and Execution

- `src/core/common.py` defines the canonical `ROOT_DIR`, `CONFIG_DIR`, and `WORKSPACE_DIR`. `ROOT_DIR = Path(__file__).resolve().parents[2]`. Configuration defaults belong under `config/`; data and output defaults belong under `workspace/`.
- Every script under `src/` must run from the repository root in both forms: `uv run src/<area>/<script>.py` and `uv run -m src.<area>.<module>`. Every package under `src/` must contain `__init__.py`. Use package imports such as `from src.core import common`. A directly executed script must add the repository root to `sys.path` safely.
- Preserve all menu handlers and the existing 22-item layout across 4 groups. The main menu runs `src/menus/menu_nguon_gv.py` and `src/menus/menu_bien_tap.py`. Menu subprocesses must use paths under `src/`; configuration paths must use `config/...`.
- After every interactive CLI menu item finishes, whether successfully or with an error, call `wait_for_menu()` to return to the main loop and keep the terminal open. The required exception is `src/ingest/process_book.py`.
- CI and other automated scripts, including `process_book.py`, must be fully non-interactive, must not call `input()`, and must return appropriate exit codes for GitHub Actions.
- GitHub Actions should call scripts under `src/notebook/`, `src/ingest/`, or `src/llm/`. Lesson lists belong in `config/*.txt`; generated output and checkpoints belong in `workspace/`. `.github/scripts/nlm_report.py` must read and write output paths in `workspace/`.

## 5. Implementation Conventions

- Any feature that reads, extracts, or uploads PDFs must use the shared helpers in `src/core/pdf_utils.py` (or `common.py`). Do not add separate PDF-opening or reading logic using `fitz.open`, `PdfReader`, or equivalent APIs.
- Prefix private/internal functions with `_`. Do not use `except BaseException` in new or refactored code. Catch specific exceptions, or catch `Exception` only when there is a clear reason and handling strategy. Fix existing violations only when relevant to the task; do not broaden the scope unnecessarily.
- New or refactored JSON writes must be atomic: write to a temporary file, then replace the destination with `os.replace()`. If this behavior is shared, place the helper in `src/core/common.py`.
- User-facing strings must be in Vietnamese.
- Any slug, filename, or directory name derived from Vietnamese text must use the shared `slugify_vi` helper in `src/core/quality_check.py`. Do not add another slugifier or strip diacritics with a regex. Preserve Vietnamese diacritics in display names as entered; infer a display name from a slug only when the input itself is an unaccented slug.
- Normalize Unicode to NFC before comparing or storing strings. Read and write text as UTF-8; write JSON with `ensure_ascii=False`.
- Do not interpolate Vietnamese text into shell commands. Use `pathlib.Path` or argument lists and quote arguments correctly.
- Any keyboard input flow using Python `input()`/`read` must preserve readline support, surrogate handling, and UTF-8 stdin/stdout/stderr configuration, following the existing `cau_hoi_llm.py`/`exam_solver.py` patterns. Bash/WSL scripts must use `read -e -r` and a UTF-8 locale (`LC_ALL=C.UTF-8`).
- When adding or changing a flow that accepts a subject, topic, or lesson name, add or update regression tests with at least these cases: `Nội Tiết` → `noi-tiet` (display `Nội Tiết`); `Đái tháo đường` → `dai-thao-duong`; `Tim mạch` → `tim-mach`; slug `noi-tiet` remains `noi-tiet` and has default label `Noi Tiet`.
- Before fixing Vietnamese text handling in one menu item, review related usages across the repository (for example, `slugify`, `input(`, and `read -`) so equivalent flows remain consistent.

## 6. Business Rules to Preserve

- PDF-to-Markdown must use incremental page processing and resumable state under `workspace/output_md/.pages/`.
- Editing outputs belong under `workspace/ket_qua/{giang_bai,raw,polished}/`.
- Preserve source prefixes `[SGK]`, `[GV]`, and `[SLIDE]`, along with Obsidian YAML and citation behavior.
- Do not rerun migrations or validation against existing JSON files in `workspace/ket_qua/giai_de/`.
- Exam/bank export is allowed only after `validate_exam_data` succeeds. If validation fails, write no output files. Preserve current provider routing, cache formats, batching/retry behavior, and `verified`/`conflict`/`ai_only` audit states.

## 7. Prompts and LLM Behavior

- Canonical prompts live in `config/prompts/*.md`. The loader is `src/core/prompts.py`; call prompts through `render_prompt(name, **kwargs)`.
- Do not hard-code system prompts, user prompt templates, formatting instructions, or multiline LLM instructions in Python.
- Use `$variable_name` or `${variable_name}` for dynamic values. Do not use Python `.format()` on prompts containing raw JSON braces. Preserve Markdown caching, placeholder checks, `FileNotFoundError` for a missing prompt, and `ValueError` for a missing variable.
- Preserve JSON schemas, medical instructions, provider routing, and control flow unless the task explicitly requests a change. `GeminiExecutor` in `src/core/ai_client.py` executes Gemini API calls. Groq is used only in existing fallback or other established flows.
- Read `docs/HUONG_DAN_PROMPT.md` before adding or renaming a prompt.
- After prompt changes, run relevant checks, including `uv run python -m compileall -q src`, a prompt import smoke check, and related tests.

## 8. Exam Solver Routing and Pipeline

- Text provider order: DeepSeek → Gemini API → Gemini Web. Image provider order: Gemini API → Gemini Web. `--backend web` forces Gemini Web for both text and images. Gemini API uses `GeminiExecutor` in `src/core/ai_client.py`; Gemini Web uses `GeminiWebEngine` in `src/core/llm_router.py` via `gemini-webapi`. Preserve current routing; “Gemini solves the exam” does not necessarily mean Gemini Flash.
- Preserve the current CLI options: `--in`, `--out`, `--subject`, `--formula-mode` (`calc_only|all|off`), `--yes`, `--web-model`, `--web-gem`, `--force`, `--backend` (`auto|web`), and `--verbose`. Default input is `workspace/de_thi/`.
- Resolve the subject before Step 1 from `--subject`, the parent directory `workspace/de_thi/<subject>/`, or a subject slug inferred from the first-page title.
- Actual pipeline order: parse the PDF with PyMuPDF through the existing preprocessing/routing; optionally have Gemini Flash review parse results in batches of at most 30 questions (with cache) before the confirmation gate; then NotebookLM performs Steps 2 and 3; finally the LLM router performs Steps 4 and 5. The 30-question batch applies only to Gemini Flash parse review, not NotebookLM.
- **Step 1:** Parse and classify Image (group 8), Long/Clinical (group 7, or a stem of at least 30 words / clinical case), and Short (hint_group 1–6).
- **Step 2:** Classify subjects only for Short questions; do not answer them. Send at most 10 Short questions per NotebookLM message, each with `id`, `stem`, and `options`. Cache in `_step2_grouped.json`. For questions NotebookLM does not classify, fall back to `hint_group`, or group 4 if the hint is invalid. Preserve the group 1–8 distribution output.
- **Gate before Step 3:** When the Step 3 cache is incomplete, ask for confirmation before retrieval. `--yes` skips this confirmation gate. Access NotebookLM through `NotebookLMClient.from_storage()` via `common.notebooklm_client()` and `common.read_notebook_id()`; do not create another NotebookLM authentication flow.
- **Step 3:** Retrieve theory for each Short and Long/Clinical question individually, one request per question. Do not retrieve image questions or batch Step 3 questions. Store `rag_by_id` in `_step3_rag.json`. On quota/rate-limit errors, save and report progress, then offer to wait 60 seconds and retry or stop. This quota prompt remains interactive even with `--yes`; if input is unavailable or EOF occurs, stop.
- **Step 4:** Solve in batches of 8 Short questions, 4 Long questions, and at most 2 image questions sharing one image. Preserve `_step4_batches.json`, batch hashing, and cache validation. A batch of 10 applies only to Step 2, not answer generation.
- **Step 5:** Python audits by comparing `answer` with `raw_key`, assigning `verified`, `conflict`, or `ai_only`. Run `validate_exam_data` before exporting. Export `<exam_id>.json`, `bank.json`, and `exams-manifest.json` under the subject directory in `workspace/ket_qua/giai_de/`, including assets for image questions. Never export if validation fails.
