# Tiền xử lý PDF của `exam_gpt` — ghi chú cho người phát triển

Tài liệu này mô tả phần đọc và hiệu đính PDF của hệ mới `src/llm/exam_gpt/`. Đây là ghi chú cấu trúc mã nguồn, không phải hướng dẫn chạy lệnh cho người dùng.

## Luồng xử lý

1. `preprocess_pdf()` bảo đảm PDF có lớp chữ. PDF cần OCR được xử lý qua tiện ích OCR dùng chung; trước khi thay PDF, chương trình giữ bản sao lưu và ghi nhật ký thay đổi dữ liệu.
2. PDF được mở qua `src.core.pdf_utils.open_pdf`. Bộ phân tích tạo `QuestionItem` từ các dòng đã làm sạch, dùng quy tắc nhận diện câu, phương án, tiêu đề/chân trang, watermark, hình và công thức.
3. Nếu bật AI review, câu hỏi được gom theo trang. Gemini nhận nội dung câu hỏi cùng PDF liên quan để hiệu đính lỗi trích xuất; kết quả được kiểm tra ID, nội dung, phương án và các dấu hiệu số/đơn vị trước khi áp dụng. Khi review không thành công hoặc không hợp lệ, giữ kết quả parse ban đầu.
4. Kết quả review thành công được lưu riêng trong `.cache/exam_gpt/`, gắn với hash PDF sau OCR và fingerprint của nội dung/cấu hình review để có thể dùng lại.

## Các thành phần và phụ thuộc

| Phần | Mã nguồn / phụ thuộc | Trách nhiệm |
| --- | --- | --- |
| Parse câu hỏi | `QuestionItem`, `parse_questions()`, `_extract_clean_lines()`, `_finalize_question()` và các regex trong `preprocess.py` | Tách câu, phương án và thành phần liên quan từ văn bản PDF. |
| Làm sạch, kiểm tra review | `_detect_anomalies()`, `_coverage()`, `_numeric_signature()`, `_validate_review_items()`, `_build_reviewed()` cùng các helper chuẩn hóa | Phát hiện điểm bất thường và chỉ nhận kết quả hiệu đính khớp câu đầu vào. |
| PDF và Unicode | `src.core.pdf_utils.open_pdf`, `src.core.quality_check` | Mở PDF và dùng quy tắc chuẩn hóa/chất lượng dùng chung; không tự tạo cách đọc PDF riêng. |
| OCR | `src.ingest.ocr_pdfs.ocr_command`, `common.tesseract_env`, `pdf_utils.inspect_pdf` | Kiểm tra PDF và gọi luồng OCR dùng chung. |
| Gemini review | `google.genai.Client`, `types.HttpOptions`, `GenerateContentConfig`, `Part` | Gửi trang PDF và dữ liệu câu hỏi tới Gemini; timeout của SDK tính bằng mili giây. |
| Prompt và cache | `config/prompts/exam_gpt_review.md`, `render_prompt()`, `.cache/exam_gpt/` | Nạp prompt chuẩn và lưu riêng kết quả review có thể tái sử dụng. |

## Cấu hình review

- Khóa: `GEMINI_API_KEYS` (danh sách phân cách bằng dấu phẩy) hoặc `GEMINI_API_KEY`.
- Model chính và dự phòng: `EXAM_GPT_REVIEW_MODEL`, `EXAM_GPT_REVIEW_FALLBACK_MODEL`.
- Tắt review: truyền `--no-ai-review`; hệ thống vẫn dùng kết quả parse PDF.

Prompt review chỉ được phép hiệu đính nội dung đã trích xuất, không giải câu hỏi. Khi thay đổi prompt, sửa file Markdown chuẩn thay vì nhúng chỉ dẫn mới vào Python.
