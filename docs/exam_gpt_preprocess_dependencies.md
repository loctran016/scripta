# Phụ thuộc tiền xử lý exam_gpt

- Parse PDF: `QuestionItem`, `parse_questions`, `_extract_clean_lines`, `_finalize_question`, `_is_watermark`, `_is_highlighted_color`, `save_page_snapshot` và các regex `SECTION_MAP`, `SHARED_CTX_RE`, `SHARED_IMG_RE`, `Q_START_RE`, `OPT_START_RE`, `HEADER_FOOTER_RE`, `NOISE_SPLIT_RE`, `ENGLISH_SNIPPET_RE`, `IMAGE_HINT_RE`, `MATH_INTENT_RE`. Mở PDF qua `src.core.pdf_utils.open_pdf`; chuẩn hóa qua `src.core.quality_check`.
- Rà soát: `_detect_anomalies`, `_coverage`, `_numeric_signature`, `_validate_review_items`, `_build_reviewed`, `_infer_key`, `_cmp_norm`, `_tidy`, `_merge_notes`; `difflib`, `Counter`, regex số/đơn vị. Nhóm mới theo trang, không theo số câu.
- Gemini: `google.genai.Client`, `types.HttpOptions` (timeout tính bằng mili giây), `GenerateContentConfig`, `Part`. Khóa `GEMINI_API_KEYS`/`GEMINI_API_KEY`; model `EXAM_GPT_REVIEW_MODEL` và `EXAM_GPT_REVIEW_FALLBACK_MODEL`.
- Prompt: `config/prompts/exam_gpt_review.md`, gọi qua `render_prompt`; cache độc lập `.cache/exam_gpt/` theo hash PDF sau OCR.
- OCR: `src.ingest.ocr_pdfs.ocr_command`, `common.tesseract_env`, `pdf_utils.inspect_pdf`; dùng `--skip-text`, file tạm, thay nguyên tử sau sao lưu và ghi nhật ký dữ liệu.
